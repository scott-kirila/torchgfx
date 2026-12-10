"""Unified Scene container, punctual PointLight/SpotLight definitions, and global cache registry."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import sys
from typing import Any, Callable
import torch
from torch import Tensor

from .resources import Mesh


def _move_val(val: Any, dev: torch.device) -> Any:
    if isinstance(val, Tensor):
        return val.to(device=dev, dtype=torch.float32)
    return val


@dataclass
class PointLight:
    """Omnidirectional punctual light with inverse-square Karis windowed range falloff."""

    position: tuple[float, float, float] | Tensor = (0.0, 2.0, 0.0)
    color: tuple[float, float, float] | Tensor = (1.0, 0.85, 0.65)
    intensity: float | Tensor = 4.0
    range: float | Tensor = 8.0

    def to(self, device: torch.device | str) -> PointLight:
        dev = torch.device(device)
        return PointLight(
            position=_move_val(self.position, dev),
            color=_move_val(self.color, dev),
            intensity=_move_val(self.intensity, dev),
            range=_move_val(self.range, dev),
        )


@dataclass
class SpotLight:
    """Cone-attenuated punctual spotlight with smooth inner/outer angular falloff."""

    position: tuple[float, float, float] | Tensor = (0.0, 3.0, 0.0)
    direction: tuple[float, float, float] | Tensor = (0.0, -1.0, 0.0)
    color: tuple[float, float, float] | Tensor = (1.0, 0.95, 0.85)
    intensity: float | Tensor = 8.0
    range: float | Tensor = 12.0
    inner_cone_deg: float | Tensor = 20.0
    outer_cone_deg: float | Tensor = 35.0

    @property
    def cos_inner(self) -> float:
        val = float(self.inner_cone_deg.item()) if isinstance(self.inner_cone_deg, Tensor) else float(self.inner_cone_deg)
        return math.cos(math.radians(val))

    @property
    def cos_outer(self) -> float:
        val = float(self.outer_cone_deg.item()) if isinstance(self.outer_cone_deg, Tensor) else float(self.outer_cone_deg)
        return math.cos(math.radians(val))

    def to(self, device: torch.device | str) -> SpotLight:
        dev = torch.device(device)
        return SpotLight(
            position=_move_val(self.position, dev),
            direction=_move_val(self.direction, dev),
            color=_move_val(self.color, dev),
            intensity=_move_val(self.intensity, dev),
            range=_move_val(self.range, dev),
            inner_cone_deg=_move_val(self.inner_cone_deg, dev),
            outer_cone_deg=_move_val(self.outer_cone_deg, dev),
        )


@dataclass
class SceneInstance:
    """Single drawable mesh instance with optional (4, 4) world transform and material."""

    mesh: Mesh
    transform: Tensor | None = None
    material: Any = None
    name: str = ""

    def model_matrix(self, device: torch.device | str | None = None) -> Tensor:
        dev = torch.device(device) if device is not None else self.mesh.device
        if self.transform is None:
            return torch.eye(4, dtype=torch.float32, device=dev)
        return self.transform.to(device=dev, dtype=torch.float32)

    def as_tuple(self, device: torch.device | str | None = None) -> tuple[Mesh, Tensor, Any]:
        mesh = self.mesh.to(device) if device is not None and self.mesh.device != torch.device(device) else self.mesh
        return (mesh, self.model_matrix(device), self.material)

    def to(self, device: torch.device | str) -> SceneInstance:
        dev = torch.device(device)
        mat = self.material.to(dev) if hasattr(self.material, "to") else self.material
        xf = self.transform.to(device=dev, dtype=torch.float32) if self.transform is not None else None
        return SceneInstance(
            mesh=self.mesh.to(dev),
            transform=xf,
            material=mat,
            name=self.name,
        )


@dataclass
class Scene:
    """Unified multi-backend scene description shared across Raster, PBR, GI, Splat, and PathTracer."""

    instances: list[SceneInstance] = field(default_factory=list)
    point_lights: list[PointLight] = field(default_factory=list)
    spot_lights: list[SpotLight] = field(default_factory=list)
    directional_light: Any = None
    env: Any = None
    splats: Any = None

    def __post_init__(self) -> None:
        normalized: list[SceneInstance] = []
        for item in self.instances:
            if isinstance(item, SceneInstance):
                normalized.append(item)
            elif isinstance(item, tuple):
                if len(item) == 3:
                    normalized.append(SceneInstance(mesh=item[0], transform=item[1], material=item[2]))
                elif len(item) == 2:
                    normalized.append(SceneInstance(mesh=item[0], transform=item[1]))
                else:
                    raise ValueError(f"Expected SceneInstance or 2/3-tuple, got tuple of length {len(item)}")
            else:
                raise TypeError(f"Expected SceneInstance or tuple, got {type(item)!r}")
        self.instances = normalized
        self.point_lights = list(self.point_lights)
        self.spot_lights = list(self.spot_lights)

    def __len__(self) -> int:
        return len(self.instances)

    @property
    def num_triangles(self) -> int:
        return sum(inst.mesh.num_faces for inst in self.instances)

    def add(
        self,
        mesh: Mesh,
        transform: Tensor | None = None,
        material: Any = None,
        name: str = "",
    ) -> SceneInstance:
        inst = SceneInstance(mesh=mesh, transform=transform, material=material, name=name)
        self.instances.append(inst)
        return inst

    def add_point_light(
        self,
        position: PointLight | tuple[float, float, float] | Tensor,
        color: tuple[float, float, float] | Tensor = (1.0, 0.85, 0.65),
        intensity: float | Tensor = 4.0,
        range: float | Tensor = 8.0,
    ) -> PointLight:
        light = (
            position
            if isinstance(position, PointLight)
            else PointLight(position=position, color=color, intensity=intensity, range=range)
        )
        self.point_lights.append(light)
        return light

    def add_spot_light(
        self,
        position: SpotLight | tuple[float, float, float] | Tensor,
        direction: tuple[float, float, float] | Tensor = (0.0, -1.0, 0.0),
        color: tuple[float, float, float] | Tensor = (1.0, 0.95, 0.85),
        intensity: float | Tensor = 8.0,
        range: float | Tensor = 12.0,
        inner_cone_deg: float | Tensor = 20.0,
        outer_cone_deg: float | Tensor = 35.0,
    ) -> SpotLight:
        light = (
            position
            if isinstance(position, SpotLight)
            else SpotLight(
                position=position,
                direction=direction,
                color=color,
                intensity=intensity,
                range=range,
                inner_cone_deg=inner_cone_deg,
                outer_cone_deg=outer_cone_deg,
            )
        )
        self.spot_lights.append(light)
        return light

    def to_render_tuples(self, device: torch.device | str | None = None) -> list[tuple[Mesh, Tensor, Any]]:
        """Return `(mesh, model_4x4, material)` 3-tuples for `PBRPipeline.render_scene` / `PathTracerPipeline`."""
        return [inst.as_tuple(device=device) for inst in self.instances]

    def shadow_casters(self, device: torch.device | str | None = None) -> list[tuple[Mesh, Tensor]]:
        """Return `(mesh, model_4x4)` 2-tuples for `ShadowMapPass`."""
        return [(inst.mesh if device is None else inst.mesh.to(device), inst.model_matrix(device)) for inst in self.instances]

    def to(self, device: torch.device | str) -> Scene:
        dev = torch.device(device)
        d_light = self.directional_light.to(dev) if hasattr(self.directional_light, "to") else self.directional_light
        env = self.env.to(dev) if hasattr(self.env, "to") else self.env
        splats = self.splats.to(dev) if hasattr(self.splats, "to") else self.splats
        return Scene(
            instances=[inst.to(dev) for inst in self.instances],
            point_lights=[pl.to(dev) for pl in self.point_lights],
            spot_lights=[sl.to(dev) for sl in self.spot_lights],
            directional_light=d_light,
            env=env,
            splats=splats,
        )


_CACHE_CLEANERS: list[Callable[[], None]] = []

_PEER_CLEANER_HOOKS: tuple[tuple[str, str], ...] = (
    ("torchgfx.metal_kernels", "clear_metal_caches"),
    ("torchgfx.gi_post", "clear_gi_caches"),
    ("torchgfx.pbr", "clear_pbr_caches"),
    ("torchgfx.shadows", "clear_shadow_caches"),
    ("torchgfx.pathtracer", "clear_pathtracer_caches"),
    ("torchgfx.splat", "clear_splat_caches"),
)


def register_cache_cleaner(fn: Callable[[], None]) -> Callable[[], None]:
    """Register a zero-argument cache cleanup callback invoked by `clear_caches()`."""
    if not callable(fn):
        raise TypeError(f"Cache cleaner must be callable, got {type(fn)!r}")
    if fn not in _CACHE_CLEANERS:
        _CACHE_CLEANERS.append(fn)
    return fn


def clear_caches() -> None:
    """Invoke all registered and discovered module-level GPU/scratch cache cleaners."""
    invoked: set[int] = set()
    for fn in list(_CACHE_CLEANERS):
        invoked.add(id(fn))
        fn()

    for mod_name, attr_name in _PEER_CLEANER_HOOKS:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            hook = getattr(mod, attr_name, None)
            if callable(hook) and id(hook) not in invoked:
                invoked.add(id(hook))
                hook()
