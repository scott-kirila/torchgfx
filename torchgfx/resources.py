"""Core GPU resources: Framebuffer, Texture2D (with F.grid_sample), and Mesh."""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from .device import default_device
from .math3d import normalize
from .unified import UnifiedBuffer, unified_memory_available


@dataclass
class Framebuffer:
    """Functional HDR color + [0, 1] depth framebuffer container.

    Attributes:
        color: (H, W, 4) float32 RGBA tensor (linear HDR space before post-processing).
        depth: (H, W) float32 depth tensor in [0.0, 1.0] (1.0 = far plane / empty).
        vis_tri_id: Optional (H, W) int64 visibility buffer from the most recent raster pass (-1 = background).
    """

    color: Tensor
    depth: Tensor
    vis_tri_id: Tensor | None = None

    @property
    def height(self) -> int:
        return int(self.color.shape[0])

    @property
    def width(self) -> int:
        return int(self.color.shape[1])

    @property
    def device(self) -> torch.device:
        return self.color.device

    @classmethod
    def create(
        cls,
        width: int,
        height: int,
        clear_color: tuple[float, float, float, float] = (0.04, 0.05, 0.08, 1.0),
        clear_depth: float = 1.0,
        device: torch.device | str | None = None,
    ) -> Framebuffer:
        dev = default_device(device)
        c = torch.tensor(clear_color, dtype=torch.float32, device=dev).view(1, 1, 4)
        color = c.expand(height, width, 4).clone()
        depth = torch.full((height, width), float(clear_depth), dtype=torch.float32, device=dev)
        return cls(color=color, depth=depth, vis_tri_id=None)

    def clear(
        self,
        clear_color: tuple[float, float, float, float] = (0.04, 0.05, 0.08, 1.0),
        clear_depth: float = 1.0,
    ) -> Framebuffer:
        """Return a freshly cleared functional Framebuffer with identical dimensions and device."""
        return Framebuffer.create(
            self.width,
            self.height,
            clear_color=clear_color,
            clear_depth=clear_depth,
            device=self.device,
        )

    def to_uint8_view(
        self,
        gamma: float | None = None,
        out_buf: UnifiedBuffer | None = None,
    ) -> Tensor:
        """Convert `(H, W, 4)` float RGBA to a contiguous CPU `(H, W, 4)` uint8 view with zero-copy on Apple Silicon.

        When running on MPS with unified memory and `METAL_ENABLED`, runs a single fused Metal
        clamp+gamma+RGBA8 quantization kernel directly into `out_buf` (reusing the buffer with zero
        per-frame allocation and zero GPU->CPU memcpy) and returns its CPU-aliased tensor view.
        """
        dev = self.color.device
        h, w = self.height, self.width
        if dev.type == "mps" and unified_memory_available():
            from . import metal_kernels as _mk

            if _mk.METAL_ENABLED:
                if (
                    out_buf is not None
                    and out_buf.is_zero_copy
                    and out_buf.device == dev
                    and out_buf.dtype == torch.uint8
                    and tuple(out_buf.shape) == (h, w, 4)
                ):
                    target = out_buf
                else:
                    target = UnifiedBuffer.empty((h, w, 4), dtype=torch.uint8, device=dev)
                _mk.metal_rgba_f32_to_u8(self.color.detach(), target.gpu, gamma=gamma)
                return target.refresh_cpu()

        rgba = self.color.detach().clamp(0.0, 1.0)
        if gamma is not None and gamma != 1.0:
            rgb = rgba[..., :3].clamp(min=1e-8).pow(1.0 / gamma)
            rgba = torch.cat([rgb, rgba[..., 3:4]], dim=-1)
        u8 = (rgba * 255.0 + 0.5).to(torch.uint8)
        if out_buf is not None and out_buf.dtype == torch.uint8 and tuple(out_buf.shape) == (h, w, 4):
            out_buf.cpu.copy_(u8.cpu() if u8.device.type != "cpu" else u8)
            return out_buf.cpu
        return u8.cpu().contiguous()

    def to_uint8(self, gamma: float | None = None) -> Tensor:
        """Convert (H, W, 4) float RGBA in [0, 1] to contiguous CPU (H, W, 4) uint8 for SDL3 / PNG."""
        return self.to_uint8_view(gamma=gamma)

    def save(self, path: str | Path, gamma: float | None = None) -> None:
        """Save the color attachment to an image file (PNG/JPG)."""
        arr = self.to_uint8(gamma=gamma).numpy()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() in {".jpg", ".jpeg"}:
            Image.fromarray(arr[..., :3], mode="RGB").save(out_path)
        else:
            Image.fromarray(arr, mode="RGBA").save(out_path)


def srgb_to_linear(srgb: Tensor) -> Tensor:
    """Exact IEC 61966-2-1 piecewise sRGB -> linear RGB conversion (autograd-safe)."""
    x = srgb.clamp(min=0.0)
    low = x / 12.92
    high = ((x.clamp(min=1e-12) + 0.055) / 1.055).pow(2.4)
    return torch.where(x <= 0.04045, low, high)


def linear_to_srgb(linear: Tensor) -> Tensor:
    """Exact IEC 61966-2-1 piecewise linear RGB -> sRGB conversion (autograd-safe)."""
    x = linear.clamp(min=0.0)
    low = x * 12.92
    high = 1.055 * x.clamp(min=1e-12).pow(1.0 / 2.4) - 0.055
    return torch.where(x <= 0.0031308, low, high)


_srgb_to_linear_fn = srgb_to_linear
_MESH_REVISION_COUNTER = itertools.count(1)


class Texture2D(nn.Module):
    """2D GPU texture backed by a (C, H, W) tensor or trainable nn.Parameter."""

    def __init__(self, data: Tensor, trainable: bool = False, build_mipmaps: bool = False) -> None:
        super().__init__()
        if data.ndim == 3 and data.shape[-1] in (1, 3, 4) and data.shape[0] not in (1, 3, 4):
            # Convert (H, W, C) -> (C, H, W)
            data = data.permute(2, 0, 1).contiguous()
        assert data.ndim == 3, f"Expected (C, H, W) texture tensor, got shape {tuple(data.shape)}"
        data = data.to(dtype=torch.float32)
        if trainable:
            self.data = nn.Parameter(data)
        else:
            self.register_buffer("data", data)
        self._build_mipmaps = build_mipmaps
        self._mip_cache_key: tuple[int, int, torch.device] | None = None
        self._mip_cache_ref: Tensor | None = None
        self._mip_cache_levels: list[Tensor] | None = None

    @property
    def channels(self) -> int:
        return int(self.data.shape[0])

    @property
    def height(self) -> int:
        return int(self.data.shape[1])

    @property
    def width(self) -> int:
        return int(self.data.shape[2])

    def mipmaps(self, max_levels: int = 6) -> list[Tensor]:
        """Generate differentiable box-filter mipmap pyramid via F.avg_pool2d (cached when non-grad)."""
        eff_max = max(1, min(int(max_levels), 16))
        can_cache = not (self.data.requires_grad and torch.is_grad_enabled())
        cache_key = (self.data._version, eff_max, self.data.device)
        if (
            can_cache
            and self._mip_cache_ref is self.data
            and self._mip_cache_key == cache_key
            and self._mip_cache_levels is not None
        ):
            return self._mip_cache_levels

        levels = [self.data]
        curr = self.data.unsqueeze(0)
        for _ in range(eff_max - 1):
            if curr.shape[-1] < 2 or curr.shape[-2] < 2:
                break
            curr = F.avg_pool2d(curr, kernel_size=2, stride=2)
            levels.append(curr.squeeze(0))

        if can_cache:
            self._mip_cache_ref = self.data
            self._mip_cache_key = cache_key
            self._mip_cache_levels = levels
        return levels

    @classmethod
    def checkerboard(
        cls,
        width: int = 256,
        height: int = 256,
        tiles: int = 8,
        color_a: tuple[float, float, float] = (0.92, 0.94, 0.98),
        color_b: tuple[float, float, float] = (0.18, 0.24, 0.36),
        trainable: bool = False,
        device: torch.device | str | None = None,
    ) -> Texture2D:
        dev = default_device(device)
        ys = torch.arange(height, device=dev) * tiles // height
        xs = torch.arange(width, device=dev) * tiles // width
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        mask = (( gx + gy ) % 2 == 0).to(torch.float32).unsqueeze(0)
        ca = torch.tensor(color_a, dtype=torch.float32, device=dev).view(3, 1, 1)
        cb = torch.tensor(color_b, dtype=torch.float32, device=dev).view(3, 1, 1)
        img = mask * ca + (1.0 - mask) * cb
        return cls(img, trainable=trainable)

    @classmethod
    def uv_grid(
        cls,
        width: int = 256,
        height: int = 256,
        cells: int = 8,
        trainable: bool = False,
        device: torch.device | str | None = None,
    ) -> Texture2D:
        """Colorful procedural UV debug texture with crisp cell borders."""
        dev = default_device(device)
        v = torch.linspace(0.0, 1.0, height, device=dev)
        u = torch.linspace(0.0, 1.0, width, device=dev)
        gv, gu = torch.meshgrid(v, u, indexing="ij")

        cu = (gu * cells).floor()
        cv = (gv * cells).floor()
        checker = ((cu + cv) % 2 == 0).to(torch.float32)

        fu = (gu * cells).frac()
        fv = (gv * cells).frac()
        border = ((fu < 0.06) | (fu > 0.94) | (fv < 0.06) | (fv > 0.94)).to(torch.float32)

        r = 0.25 + 0.65 * gu
        g = 0.20 + 0.60 * (1.0 - gv)
        b = 0.35 + 0.55 * (1.0 - 0.5 * (gu + gv))
        base = torch.stack([r, g, b], dim=0) * (0.72 + 0.28 * checker.unsqueeze(0))
        img = base * (1.0 - 0.75 * border.unsqueeze(0)) + 0.95 * border.unsqueeze(0)
        return cls(img.clamp(0.0, 1.0), trainable=trainable)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        srgb_to_linear: bool = True,
        trainable: bool = False,
        device: torch.device | str | None = None,
        is_data: bool = False,
        flip_green: bool = False,
    ) -> Texture2D:
        dev = default_device(device)
        pil = Image.open(path).convert("RGBA")
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).to(dev).permute(2, 0, 1).contiguous()
        if flip_green:
            t = t.clone()
            t[1] = 1.0 - t[1]
        if srgb_to_linear and not is_data:
            t = torch.cat([_srgb_to_linear_fn(t[:3]), t[3:4]], dim=0)
        return cls(t, trainable=trainable)


def sample2d(
    texture: Texture2D | Tensor,
    uv: Tensor,
    mode: str = "bilinear",
    wrap: str = "repeat",
    mip_level: int = 0,
) -> Tensor:
    """Hardware-style UV texture sampler backed by F.grid_sample.

    Args:
        texture: Texture2D or (C, H, W) float32 tensor.
        uv: (..., 2) UV coordinates in [0, 1] (u horizontal, v vertical).
        mode: 'bilinear' or 'nearest'.
        wrap: 'repeat', 'clamp', or 'mirror'.
        mip_level: Optional mipmap LOD index when sampling a Texture2D.

    Returns:
        (..., C) sampled texels preserving autograd wrt both texture and uv.
    """
    if isinstance(texture, Texture2D):
        if mip_level > 0:
            lvl = int(mip_level)
            levels = texture.mipmaps(lvl + 1)
            tex = levels[min(lvl, len(levels) - 1)]
        else:
            tex = texture.data
    else:
        tex = texture

    orig_shape = uv.shape[:-1]
    uv_flat = uv.reshape(1, 1, -1, 2)

    if wrap == "repeat":
        uv_wrapped = uv_flat - torch.floor(uv_flat)
        h_tex, w_tex = int(tex.shape[1]), int(tex.shape[2])
        tex_x = torch.cat([tex[:, :, -1:], tex, tex[:, :, :1]], dim=2)
        tex_in = torch.cat([tex_x[:, -1:, :], tex_x, tex_x[:, :1, :]], dim=1)
        gx = 2.0 * (uv_wrapped[..., 0] * float(w_tex) + 1.0) / float(w_tex + 2) - 1.0
        gy = 2.0 * ((1.0 - uv_wrapped[..., 1]) * float(h_tex) + 1.0) / float(h_tex + 2) - 1.0
        padding_mode = "border"
    elif wrap == "mirror":
        period = uv_flat - 2.0 * torch.floor(uv_flat * 0.5)
        uv_wrapped = torch.where(period <= 1.0, period, 2.0 - period)
        tex_in = tex
        gx = uv_wrapped[..., 0] * 2.0 - 1.0
        gy = (1.0 - uv_wrapped[..., 1]) * 2.0 - 1.0
        padding_mode = "reflection"
    else:
        uv_wrapped = uv_flat
        tex_in = tex
        gx = uv_wrapped[..., 0] * 2.0 - 1.0
        gy = (1.0 - uv_wrapped[..., 1]) * 2.0 - 1.0
        padding_mode = "border"

    grid = torch.stack([gx, gy], dim=-1)

    sampled = F.grid_sample(
        tex_in.unsqueeze(0),
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=False,
    )
    # sampled: (1, C, 1, N) -> (N, C) -> (*orig_shape, C)
    c = tex.shape[0]
    return sampled.squeeze(0).squeeze(1).transpose(0, 1).reshape(*orig_shape, c)


@dataclass
class Mesh:
    """Indexed triangle mesh container with procedural geometry generators."""

    vertices: Tensor        # (V, 3) float32
    faces: Tensor           # (F, 3) int64 CCW indices
    normals: Tensor         # (V, 3) float32
    uvs: Tensor             # (V, 2) float32
    colors: Tensor | None = None  # Optional (V, 3) float32
    _revision: int = field(
        default_factory=lambda: next(_MESH_REVISION_COUNTER),
        init=False,
        repr=False,
        compare=False,
    )

    @property
    def revision(self) -> int:
        """Monotonic collision-free revision ID incremented on creation or geometry mutation."""
        return self._revision

    def bump_revision(self) -> int:
        """Increment and return this mesh's revision counter after in-place tensor updates."""
        self._revision = next(_MESH_REVISION_COUNTER)
        return self._revision

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])

    @property
    def device(self) -> torch.device:
        return self.vertices.device

    def to(self, device: torch.device | str) -> Mesh:
        dev = torch.device(device)
        return Mesh(
            vertices=self.vertices.to(dev),
            faces=self.faces.to(dev),
            normals=self.normals.to(dev),
            uvs=self.uvs.to(dev),
            colors=self.colors.to(dev) if self.colors is not None else None,
        )

    def recompute_normals(self) -> Mesh:
        """Differentiably compute area-weighted vertex normals from current vertices and faces."""
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        face_normals = torch.linalg.cross(v1 - v0, v2 - v0)

        v_normals = torch.zeros_like(self.vertices)
        for corner in range(3):
            idx = self.faces[:, corner].unsqueeze(-1).expand(-1, 3)
            v_normals = v_normals.scatter_add(0, idx, face_normals)
        return Mesh(
            vertices=self.vertices,
            faces=self.faces,
            normals=normalize(v_normals),
            uvs=self.uvs,
            colors=self.colors,
        )

    @classmethod
    def cube(cls, size: float = 1.0, device: torch.device | str | None = None) -> Mesh:
        """Create a 24-vertex (split-normal, textured) CCW cube centered at origin."""
        dev = default_device(device)
        h = size * 0.5
        # 6 faces: (normal, tangent_u, tangent_v)
        face_specs = [
            ((0, 0, 1), (1, 0, 0), (0, 1, 0)),   # +Z front
            ((0, 0, -1), (-1, 0, 0), (0, 1, 0)), # -Z back
            ((1, 0, 0), (0, 0, -1), (0, 1, 0)),  # +X right
            ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),  # -X left
            ((0, 1, 0), (1, 0, 0), (0, 0, -1)),  # +Y top
            ((0, -1, 0), (1, 0, 0), (0, 0, 1)),  # -Y bottom
        ]
        verts, norms, uvs, faces = [], [], [], []
        for fi, (n, tu, tv) in enumerate(face_specs):
            nt = torch.tensor(n, dtype=torch.float32, device=dev)
            ut = torch.tensor(tu, dtype=torch.float32, device=dev)
            vt = torch.tensor(tv, dtype=torch.float32, device=dev)
            center = nt * h
            corners = [
                center - ut * h - vt * h,
                center + ut * h - vt * h,
                center + ut * h + vt * h,
                center - ut * h + vt * h,
            ]
            verts.extend(corners)
            norms.extend([nt] * 4)
            uvs.extend([
                torch.tensor([0.0, 0.0], device=dev),
                torch.tensor([1.0, 0.0], device=dev),
                torch.tensor([1.0, 1.0], device=dev),
                torch.tensor([0.0, 1.0], device=dev),
            ])
            base = fi * 4
            faces.append([base + 0, base + 1, base + 2])
            faces.append([base + 0, base + 2, base + 3])

        return cls(
            vertices=torch.stack(verts),
            faces=torch.tensor(faces, dtype=torch.int64, device=dev),
            normals=torch.stack(norms),
            uvs=torch.stack(uvs),
        )

    @classmethod
    def torus(
        cls,
        major_r: float = 1.0,
        minor_r: float = 0.35,
        major_segments: int = 48,
        minor_segments: int = 24,
        device: torch.device | str | None = None,
    ) -> Mesh:
        """Create a smooth UV-mapped CCW torus in the XZ/XY plane (ring around Y axis)."""
        dev = default_device(device)
        u = torch.linspace(0.0, 1.0, major_segments + 1, device=dev)
        v = torch.linspace(0.0, 1.0, minor_segments + 1, device=dev)
        gu, gv = torch.meshgrid(u, v, indexing="ij")

        theta = gu * (2.0 * math.pi)
        phi = gv * (2.0 * math.pi)

        cos_t, sin_t = torch.cos(theta), torch.sin(theta)
        cos_p, sin_p = torch.cos(phi), torch.sin(phi)

        # Ring around Z or Y: ring in XZ plane around Y axis
        ring = major_r + minor_r * cos_p
        x = ring * cos_t
        y = minor_r * sin_p
        z = -ring * sin_t

        nx = cos_p * cos_t
        ny = sin_p
        nz = -cos_p * sin_t

        vertices = torch.stack([x, y, z], dim=-1).reshape(-1, 3)
        normals = normalize(torch.stack([nx, ny, nz], dim=-1).reshape(-1, 3))
        uvs = torch.stack([gu * 2.0, gv], dim=-1).reshape(-1, 2)

        stride = minor_segments + 1
        ii = torch.arange(major_segments, device=dev).unsqueeze(1).expand(major_segments, minor_segments)
        jj = torch.arange(minor_segments, device=dev).unsqueeze(0).expand(major_segments, minor_segments)

        i00 = (ii * stride + jj).reshape(-1)
        i10 = ((ii + 1) * stride + jj).reshape(-1)
        i11 = ((ii + 1) * stride + (jj + 1)).reshape(-1)
        i01 = (ii * stride + (jj + 1)).reshape(-1)

        f1 = torch.stack([i00, i10, i11], dim=-1)
        f2 = torch.stack([i00, i11, i01], dim=-1)
        faces = torch.cat([f1, f2], dim=0).to(torch.int64)
        return cls(vertices=vertices, faces=faces, normals=normals, uvs=uvs)

    @classmethod
    def uv_sphere(
        cls,
        radius: float = 1.0,
        lat_segments: int = 24,
        lon_segments: int = 36,
        device: torch.device | str | None = None,
    ) -> Mesh:
        """Create a UV-mapped CCW sphere centered at origin."""
        dev = default_device(device)
        v = torch.linspace(0.0, 1.0, lat_segments + 1, device=dev)
        u = torch.linspace(0.0, 1.0, lon_segments + 1, device=dev)
        gv, gu = torch.meshgrid(v, u, indexing="ij")

        phi = (1.0 - gv) * math.pi  # v=1 -> north pole (+Y), v=0 -> south pole (-Y)
        theta = gu * (2.0 * math.pi)

        sin_p, cos_p = torch.sin(phi), torch.cos(phi)
        sin_t, cos_t = torch.sin(theta), torch.cos(theta)

        nx = sin_p * cos_t
        ny = cos_p
        nz = -sin_p * sin_t

        normals = torch.stack([nx, ny, nz], dim=-1).reshape(-1, 3)
        vertices = normals * radius
        uvs = torch.stack([gu, gv], dim=-1).reshape(-1, 2)

        stride = lon_segments + 1
        ii = torch.arange(lat_segments, device=dev).unsqueeze(1).expand(lat_segments, lon_segments)
        jj = torch.arange(lon_segments, device=dev).unsqueeze(0).expand(lat_segments, lon_segments)

        i00 = ii * stride + jj
        i10 = (ii + 1) * stride + jj
        i11 = (ii + 1) * stride + (jj + 1)
        i01 = ii * stride + (jj + 1)

        # ii=0 is south pole (phi=pi, -Y) where i00 == i01 geometrically;
        # ii=lat_segments-1 reaches north pole (phi=0, +Y) where i10 == i11 geometrically.
        # Outward CCW winding: (i00, i01, i11) [skip ii=0] and (i00, i11, i10) [skip ii=lat_segments-1].
        f1 = torch.stack([i00[1:], i01[1:], i11[1:]], dim=-1).reshape(-1, 3)
        f2 = torch.stack([i00[:-1], i11[:-1], i10[:-1]], dim=-1).reshape(-1, 3)
        faces = torch.cat([f1, f2], dim=0).to(torch.int64)
        return cls(vertices=vertices, faces=faces, normals=normals, uvs=uvs)

    @classmethod
    def plane(
        cls,
        width: float = 4.0,
        depth: float = 4.0,
        uv_scale: float = 2.0,
        device: torch.device | str | None = None,
    ) -> Mesh:
        """Create a horizontal XZ ground plane facing +Y."""
        dev = default_device(device)
        hw, hd = width * 0.5, depth * 0.5
        vertices = torch.tensor(
            [[-hw, 0.0, hd], [hw, 0.0, hd], [hw, 0.0, -hd], [-hw, 0.0, -hd]],
            dtype=torch.float32,
            device=dev,
        )
        normals = torch.tensor([[0.0, 1.0, 0.0]] * 4, dtype=torch.float32, device=dev)
        uvs = torch.tensor(
            [[0.0, 0.0], [uv_scale, 0.0], [uv_scale, uv_scale], [0.0, uv_scale]],
            dtype=torch.float32,
            device=dev,
        )
        faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int64, device=dev)
        return cls(vertices=vertices, faces=faces, normals=normals, uvs=uvs)

    @classmethod
    def from_obj(cls, path: str | Path, device: torch.device | str | None = None) -> Mesh:
        """Load a wavefront .OBJ triangle/polygon mesh with optional UVs and normals."""
        dev = default_device(device)
        raw_v: list[list[float]] = []
        raw_vt: list[list[float]] = []
        raw_vn: list[list[float]] = []
        out_v: list[list[float]] = []
        out_vt: list[list[float]] = []
        out_vn: list[list[float]] = []
        vert_cache: dict[tuple[int, int, int], int] = {}
        faces: list[list[int]] = []
        missing_vn = False

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                cmd = parts[0]
                if cmd == "v":
                    raw_v.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif cmd == "vt":
                    raw_vt.append([float(parts[1]), float(parts[2])])
                elif cmd == "vn":
                    raw_vn.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif cmd == "f":
                    poly_indices: list[int] = []
                    for tok in parts[1:]:
                        segs = tok.split("/")
                        vi = int(segs[0])
                        vi = vi - 1 if vi > 0 else len(raw_v) + vi
                        if len(segs) > 1 and segs[1]:
                            ti_raw = int(segs[1])
                            ti = ti_raw - 1 if ti_raw > 0 else len(raw_vt) + ti_raw
                        else:
                            ti = -1
                        if len(segs) > 2 and segs[2]:
                            ni_raw = int(segs[2])
                            ni = ni_raw - 1 if ni_raw > 0 else len(raw_vn) + ni_raw
                        else:
                            ni = -1
                        if not (0 <= ni < len(raw_vn)):
                            missing_vn = True
                        key = (vi, ti, ni)
                        if key not in vert_cache:
                            vert_cache[key] = len(out_v)
                            out_v.append(raw_v[vi])
                            out_vt.append(raw_vt[ti] if 0 <= ti < len(raw_vt) else [0.0, 0.0])
                            out_vn.append(raw_vn[ni] if 0 <= ni < len(raw_vn) else [0.0, 1.0, 0.0])
                        poly_indices.append(vert_cache[key])
                    for k in range(1, len(poly_indices) - 1):
                        faces.append([poly_indices[0], poly_indices[k], poly_indices[k + 1]])

        mesh = cls(
            vertices=torch.tensor(out_v, dtype=torch.float32, device=dev),
            faces=torch.tensor(faces, dtype=torch.int64, device=dev),
            normals=torch.tensor(out_vn, dtype=torch.float32, device=dev),
            uvs=torch.tensor(out_vt, dtype=torch.float32, device=dev),
        )
        if not raw_vn or missing_vn:
            mesh = mesh.recompute_normals()
        return mesh

