"""Read an undistorted COLMAP sparse model in its original world coordinates."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .math3d import Camera
from .splat import GaussianCloud


class PinholeCamera(Camera):
    """A calibrated camera with independent focal lengths and a principal point."""

    def __init__(self, eye, forward, up, intrinsics, device, near=0.01, far=1000.0):
        fx, fy, cx, cy = intrinsics  # normalized by image width / height
        eye = torch.as_tensor(eye, dtype=torch.float32, device=device)
        forward = torch.as_tensor(forward, dtype=torch.float32, device=device)
        up = torch.as_tensor(up, dtype=torch.float32, device=device)
        super().__init__(eye, eye + forward, up, 2 * math.atan(0.5 / fy), fy / fx, near, far)
        self.intrinsics = np.array(intrinsics)
        self._projection = super().proj
        self._projection[0, 2] = 1 - 2 * cx
        self._projection[1, 2] = 2 * cy - 1

    def crop(self, image_width, image_height, x, y, width, height):
        """Reframe an axis-aligned pixel crop without moving the camera center."""
        fx, fy, cx, cy = self.intrinsics
        k = (
            fx * image_width / width,
            fy * image_height / height,
            (cx * image_width - x) / width,
            (cy * image_height - y) / height,
        )
        return PinholeCamera(self.eye, self.target - self.eye, self.up, k, self.device, self.near, self.far)

    def generate_rays(self, height, width):
        fx, fy, cx, cy = self.intrinsics
        y = (torch.arange(height, device=self.device) + 0.5) / height
        x = (torch.arange(width, device=self.device) + 0.5) / width
        v, u = torch.meshgrid(y, x, indexing="ij")
        local = torch.stack([(u - cx) / fx, (cy - v) / fy, -torch.ones_like(u)], dim=-1)
        directions = torch.nn.functional.normalize(local @ self.view[:3, :3], dim=-1)
        return self.eye.expand_as(directions), directions, torch.stack((u, v), dim=-1)

    @property
    def proj(self):
        return self._projection


@dataclass
class View:
    path: Path
    camera: PinholeCamera
    orientation: np.ndarray  # world-from-camera, COLMAP axes (right, down, forward)
    size: tuple[int, int]
    rgb: torch.Tensor | None = None

    def image(self, width: int) -> Image.Image:
        with Image.open(self.path) as im:
            return im.convert("RGB").resize(
                (width, max(1, round(width * self.size[1] / self.size[0]))), Image.Resampling.LANCZOS
            )


def _rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _unpack(stream, fmt):
    fmt = "<" + fmt
    return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))


def registered_images(model):
    cameras = {}
    with (model / "cameras.bin").open("rb") as f:
        for _ in range(_unpack(f, "Q")[0]):
            idx, kind, width, height = _unpack(f, "iiQQ")
            if kind == 0:
                fx, cx, cy = _unpack(f, "3d")
                fy = fx
            elif kind == 1:
                fx, fy, cx, cy = _unpack(f, "4d")
            else:
                raise ValueError(f"Camera model {kind} needs COLMAP image_undistorter before fitting")
            cameras[idx] = (width, height), (fx / width, fy / height, cx / width, cy / height)
    images = []
    with (model / "images.bin").open("rb") as f:
        for _ in range(_unpack(f, "Q")[0]):
            _, *pose, cam_id = _unpack(f, "i7di")
            name = bytearray()
            while (char := f.read(1)) != b"\0":
                if not char:
                    raise ValueError("Truncated COLMAP image name")
                name.extend(char)
            n = _unpack(f, "Q")[0]
            dtype = np.dtype([("xy", "<f8", (2,)), ("id", "<i8")])
            observations = np.frombuffer(f.read(n * 24), dtype=dtype, count=n)
            valid = observations[observations["id"] >= 0]
            rotation = _rotation(np.array(pose[:4])).T
            eye = -rotation @ np.array(pose[4:])
            images.append((name.decode(), eye, rotation, *cameras[cam_id], valid))
    return sorted(images, key=lambda record: record[0])


def load_scene(root: Path, width: int, device, max_points: int | None = None):
    model = root / "sparse" / "0"
    if not model.exists():
        model = root / "sparse"
    records = registered_images(model)
    if len(records) < 3:
        raise ValueError("At least three registered images are required")
    with (model / "points3D.bin").open("rb") as f:
        n = _unpack(f, "Q")[0]
        if not n:
            raise ValueError("The COLMAP model contains no sparse points")
        ids = np.empty(n, dtype=np.int64)
        xyz = np.empty((n, 3), dtype=np.float32)
        for i in range(n):
            idx, x, y, z, _, _, _, _, track = _unpack(f, "Q3d3BdQ")
            ids[i], xyz[i] = idx, (x, y, z)
            f.seek(8 * track, 1)
    order = np.argsort(ids)
    ids, xyz = ids[order], xyz[order]
    sums = np.zeros_like(xyz)
    hits = np.zeros(n, np.int32)
    train, heldout = [], []
    centers = np.stack([entry[1] for entry in records])
    extent = float(np.quantile(np.linalg.norm(centers - np.median(centers, axis=0), axis=1), 0.9))
    if extent <= 1e-8:
        raise ValueError("Degenerate COLMAP camera baseline")
    for i, (name, eye, rot, size, intrinsics, obs) in enumerate(records):
        cam = PinholeCamera(eye, rot[:, 2], -rot[:, 1], intrinsics, device, extent * 0.001, extent * 1000)
        view = View(root / "images" / name, cam, rot, size)
        if i % 8 == 0:
            heldout.append(view)
            continue
        rgb = np.array(view.image(width))
        view.rgb = torch.from_numpy(rgb)  # keep the complete capture in uint8 on the host
        train.append(view)
        # COLMAP's stored colors may average test views. Recover colors from training tracks only.
        sel = np.searchsorted(ids, obs["id"])
        valid = (sel < n) & (ids[np.minimum(sel, n - 1)] == obs["id"])
        xy = (obs["xy"][valid] * (np.array(rgb.shape[1::-1]) / size)).astype(int)
        xy = np.clip(xy, 0, np.array(rgb.shape[1::-1]) - 1)
        np.add.at(sums, sel[valid], rgb[xy[:, 1], xy[:, 0]])
        np.add.at(hits, sel[valid], 1)
    keep = np.where((hits >= 2) & np.isfinite(xyz).all(axis=1))[0]
    if not len(keep):
        raise ValueError("No sparse points are observed by two training cameras")
    if max_points and len(keep) > max_points:
        keep = np.random.default_rng(7).choice(keep, max_points, replace=False)
    return train, heldout, xyz[keep], sums[keep] / (255 * hits[keep, None]), extent


def seed_cloud(xyz, rgb, extent, device):
    # Estimate local point spacing from neighbors in three spatial orderings.
    # Morton order preserves locality without a quadratic all-pairs distance matrix.
    lo, hi = np.quantile(xyz, [0.005, 0.995], axis=0)
    coords = np.clip((xyz - lo) / np.maximum(hi - lo, 1e-8) * 65535, 0, 65535).astype(np.uint64)
    nearest = np.full(len(xyz), np.inf)
    for axes in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        code = np.zeros(len(xyz), dtype=np.uint64)
        for bit in range(16):
            for offset, axis in enumerate(axes):
                code |= ((coords[:, axis] >> bit) & 1) << (3 * bit + offset)
        order = code.argsort()
        pts = xyz[order]
        dist = nearest[order]
        for k in range(1, min(9, len(pts))):
            delta = np.linalg.norm(pts[k:] - pts[:-k], axis=1)
            np.minimum(dist[k:], delta, out=dist[k:])
            np.minimum(dist[:-k], delta, out=dist[:-k])
        nearest[order] = dist
    radius = np.clip(nearest * 1.2, extent * 0.0008, extent * 0.065)
    n = len(xyz)
    scales = np.repeat(np.log(radius[:, None]), 3, axis=1)
    colors = np.zeros((n, 4, 3), np.float32)
    colors[:, 0] = rgb
    quats = np.zeros((n, 4), np.float32)
    quats[:, 0] = 1
    params = (xyz, scales, quats, np.full((n, 1), -1.7), colors)
    return GaussianCloud(
        *(torch.as_tensor(p, dtype=torch.float32, device=device) for p in params), trainable=True
    )


def distant_cloud(views, extent, device, count=8192):
    """Represent distant scenery with ordinary PLY-exportable splats on a sphere."""
    centers = np.array([v.camera.eye.tolist() for v in views])
    center = np.median(centers, axis=0)
    radius = 12 * extent
    index = np.arange(count)
    y = 1 - 2 * (index + 0.5) / count
    azimuth = index * (math.pi * (3 - math.sqrt(5)))
    ring = np.sqrt(1 - y * y)
    xyz = center + radius * np.stack((ring * np.cos(azimuth), y, ring * np.sin(azimuth)), axis=1)
    # Use the median projected training pixel, which resists occasional foreground occlusion.
    samples = np.full((len(views), count, 3), np.nan, dtype=np.float32)
    for i, view in enumerate(views):
        local = (xyz - centers[i]) @ view.orientation
        fx, fy, cx, cy = view.camera.intrinsics
        z = local[:, 2].clip(1e-8)
        u, v = fx * local[:, 0] / z + cx, fy * local[:, 1] / z + cy
        ok = (local[:, 2] > 0) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        img = view.rgb.numpy()
        samples[i, ok] = img[(v[ok] * img.shape[0]).astype(int), (u[ok] * img.shape[1]).astype(int)] / 255
    seen = np.isfinite(samples[..., 0]).any(axis=0)
    rgb = np.nanmedian(samples[:, seen], axis=0)
    n = len(rgb)
    colors = np.zeros((n, 4, 3), np.float32)
    colors[:, 0] = rgb
    quats = np.zeros((n, 4), np.float32)
    quats[:, 0] = 1
    scale = min(radius * math.sqrt(4 * math.pi / count) * 0.85, 5.0)
    params = (xyz[seen], np.full((n, 3), math.log(scale)), quats, np.full((n, 1), 1.6), colors)
    return GaussianCloud(*(torch.as_tensor(p, dtype=torch.float32, device=device) for p in params))
