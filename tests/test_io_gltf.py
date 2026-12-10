"""Unit, round-trip, color-space, UV-orientation, and PBR rendering tests for `torchgfx.io_gltf`."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import pytest
import torch

import torchgfx as gfx
from torchgfx.io_gltf import (
    _parse_gltf_container,
    _read_accessor_numpy,
    load_glb,
    load_gltf,
    load_hdr_environment,
    parse_rgbe_hdr,
    write_glb,
    write_rgbe_hdr,
)
from torchgfx.pbr import EnvironmentIBL, PBRMaterial, PBRPipeline

MPS_AVAILABLE = torch.backends.mps.is_available()


def _make_upright_quad(device: torch.device | str = "cpu") -> gfx.Mesh:
    """Create a +Z-facing upright quad in `[-1, 1]^2` with TorchGFX UVs (`v=0` bottom, `v=1` top)."""
    dev = torch.device(device)
    verts = torch.tensor(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
        device=dev,
    )
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int64, device=dev)
    norms = torch.tensor([[0.0, 0.0, 1.0]] * 4, dtype=torch.float32, device=dev)
    uvs = torch.tensor(
        [
            [0.0, 0.0],  # bottom-left
            [1.0, 0.0],  # bottom-right
            [1.0, 1.0],  # top-right
            [0.0, 1.0],  # top-left
        ],
        dtype=torch.float32,
        device=dev,
    )
    return gfx.Mesh(vertices=verts, faces=faces, normals=norms, uvs=uvs)


def test_glb_roundtrip_pbr_materials_srgb_and_uv_orientation(tmp_path: Path) -> None:
    """Verify `.glb` round-trip preserves geometry, transforms, sRGB/linear textures, extensions, and UV orientation."""
    dev = torch.device("cpu")
    quad = _make_upright_quad(dev)

    # Asymmetric texture: top half (rows 0..15) pure RED in linear RGB, bottom half (rows 16..31) pure BLUE,
    # with an intermediate mid-gray patch (0.214041 -> sRGB ~0.50) to verify exact IEC 61966-2-1 sRGB round-trip!
    albedo_data = torch.zeros((3, 32, 32), dtype=torch.float32, device=dev)
    albedo_data[0, :16, :] = 0.85   # top half red
    albedo_data[2, 16:, :] = 0.85   # bottom half blue
    albedo_data[:, 12:20, 12:20] = 0.21404114  # mid-gray patch

    # Non-trivial linear tangent-space normal map & linear ORM map (R=AO, G=Roughness, B=Metallic)
    normal_data = torch.tensor([0.55, 0.45, 0.98], dtype=torch.float32, device=dev).view(3, 1, 1).expand(3, 16, 16).clone()
    orm_data = torch.zeros((3, 16, 16), dtype=torch.float32, device=dev)
    orm_data[0] = 0.62  # AO
    orm_data[1] = 0.28  # Roughness
    orm_data[2] = 0.84  # Metallic

    mat_quad = PBRMaterial(
        albedo=(0.95, 0.92, 0.90),
        metallic=0.90,
        roughness=0.80,
        normal_scale=0.75,
        uv_scale=(1.0, 1.0),
        emission=(2.4, 0.6, 0.1),
        albedo_map=gfx.Texture2D(albedo_data),
        normal_map=gfx.Texture2D(normal_data),
        orm_map=gfx.Texture2D(orm_data),
    )
    model_quad = gfx.translate((0.0, 0.0, -0.2), device=dev)

    sphere = gfx.Mesh.uv_sphere(radius=0.6, lat_segments=12, lon_segments=16, device=dev)
    model_sphere = (
        gfx.translate((1.5, -0.4, 0.3), device=dev)
        @ gfx.rotate_axis_angle((0.0, 1.0, 0.0), 0.65, device=dev)
        @ gfx.scale((1.2, 0.9, 1.1), device=dev)
    )
    mat_glass = PBRMaterial(
        albedo=(0.98, 0.99, 1.0),
        metallic=0.0,
        roughness=0.06,
        ior=1.52,
        transmission=0.92,
        absorption_color=(0.82, 0.95, 1.0),
        uv_scale=(2.0, 1.5),
    )

    glb_path = write_glb(tmp_path / "roundtrip.glb", [(quad, model_quad, mat_quad), (sphere, model_sphere, mat_glass)])
    assert glb_path.exists()
    raw_hdr = glb_path.read_bytes()[:12]
    magic, version, total_len = struct.unpack("<III", raw_hdr)
    assert magic == 0x46546C67 and version == 2 and total_len == glb_path.stat().st_size
    doc, buffers, _ = _parse_gltf_container(glb_path)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    tangent = _read_accessor_numpy(doc, buffers, attrs["TANGENT"])
    np.testing.assert_allclose(tangent, np.tile([1, 0, 0, 1], (4, 1)))

    loaded = load_glb(glb_path, device=dev)
    assert len(loaded) == 2

    m0, t0, p0 = loaded[0]
    assert torch.allclose(m0.vertices, quad.vertices, atol=1e-6)
    assert torch.allclose(m0.normals, quad.normals, atol=1e-5)
    assert torch.allclose(m0.uvs, quad.uvs, atol=1e-6)
    assert torch.equal(m0.faces, quad.faces)
    assert torch.allclose(t0, model_quad, atol=1e-6)

    assert p0.albedo == pytest.approx(mat_quad.albedo, abs=1e-5)
    assert p0.metallic == pytest.approx(0.90, abs=1e-5)
    assert p0.roughness == pytest.approx(0.80, abs=1e-5)
    assert p0.normal_scale == pytest.approx(0.75, abs=1e-5)
    assert p0.emission == pytest.approx((2.4, 0.6, 0.1), abs=1e-4)
    assert p0.albedo_map is not None and p0.normal_map is not None and p0.orm_map is not None

    # Verify sRGB baseColorTexture decoded back to linear RGB (not raw 0.50 sRGB!)
    assert torch.allclose(p0.albedo_map.data, albedo_data, atol=1.5 / 255.0)
    # Verify linear normal_map and linear ORM [AO, Rough, Metal] were NOT corrupted by sRGB gamma!
    assert torch.allclose(p0.normal_map.data, normal_data, atol=1.0 / 255.0)
    assert torch.allclose(p0.orm_map.data, orm_data, atol=1.0 / 255.0)

    m1, t1, p1 = loaded[1]
    assert m1.num_vertices == sphere.num_vertices and m1.num_faces == sphere.num_faces
    assert torch.allclose(t1, model_sphere, atol=1e-5)
    assert p1.transmission == pytest.approx(0.92, abs=1e-5)
    assert p1.ior == pytest.approx(1.52, abs=1e-5)
    assert p1.absorption_color == pytest.approx((0.82, 0.95, 1.0), abs=1e-5)

    # Render quad before & after `.glb` round-trip through RasterPipeline (`sample2d`) to verify top=RED, bottom=BLUE!
    cam = gfx.Camera.create(eye=(0.0, 0.0, 2.4), target=(0.0, 0.0, -0.2), fov_deg=50.0, aspect=1.0, device=dev)
    unlit_pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), mode="hard")
    mvp_orig = cam.mvp(model_quad)
    mvp_load = cam.mvp(t0)

    fb_orig = unlit_pipe(
        gfx.Framebuffer.create(64, 64, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev),
        mesh=quad,
        mvp=mvp_orig,
        albedo_tex=mat_quad.albedo_map,
    )
    fb_load = unlit_pipe(
        gfx.Framebuffer.create(64, 64, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev),
        mesh=m0,
        mvp=mvp_load,
        albedo_tex=p0.albedo_map,
    )

    top_rgb = fb_load.color[14, 32, :3]
    bot_rgb = fb_load.color[50, 32, :3]
    assert float(top_rgb[0]) > 0.75 and float(top_rgb[2]) < 0.05, f"Top of quad should render RED, got {top_rgb.tolist()}"
    assert float(bot_rgb[2]) > 0.75 and float(bot_rgb[0]) < 0.05, f"Bottom of quad should render BLUE, got {bot_rgb.tolist()}"
    assert float((fb_orig.color - fb_load.color).abs().max().item()) < 0.02


def test_gltf_json_interleaved_stride_quaternion_hierarchy_and_auto_normals(tmp_path: Path) -> None:
    """Verify `.gltf` + external `.bin` + base64 PNG + interleaved `byteStride` + parent->child TRS hierarchy."""
    # Interleaved 4-vertex TRIANGLE_STRIP quad (`byteStride = 20`: 3x float32 POSITION + 2x float32 TEXCOORD_0)
    # Strip order: (-0.5,-0.5,0), (0.5,-0.5,0), (-0.5,0.5,0), (0.5,0.5,0) -> 2 CCW +Z triangles!
    interleaved = np.array(
        [
            [-0.5, -0.5, 0.0, 0.0, 1.0],
            [0.5, -0.5, 0.0, 1.0, 1.0],
            [-0.5, 0.5, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 1.0, 0.0],
        ],
        dtype="<f4",
    )
    indices = np.array([0, 1, 2, 3], dtype="<u1")
    bin_bytes = interleaved.tobytes() + indices.tobytes()
    (tmp_path / "geom.bin").write_bytes(bin_bytes)

    # Embedded 4x4 green PNG via data URI
    png_arr = np.full((4, 4, 3), [30, 220, 60], dtype=np.uint8)
    png_buf = io.BytesIO()
    Image.fromarray(png_arr, mode="RGB").save(png_buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(png_buf.getvalue()).decode("ascii")

    # Parent node: translate(1, 2, -0.5) @ rotate_y(+90 deg) @ scale(2, 2, 2)
    # Child node: translate(0, 0, 1) -> local origin maps to parent * (0, 0, 1, 1) = (1 + 2*1, 2, -0.5) = (3.0, 2.0, -0.5)!
    s45 = math.sin(math.pi * 0.25)
    c45 = math.cos(math.pi * 0.25)
    gltf_doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {
                "name": "parent",
                "translation": [1.0, 2.0, -0.5],
                "rotation": [0.0, s45, 0.0, c45],
                "scale": [2.0, 2.0, 2.0],
                "children": [1],
            },
            {
                "name": "child_quad",
                "translation": [0.0, 0.0, 1.0],
                "mesh": 0,
            },
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                        "indices": 2,
                        "material": 0,
                        "mode": 5,  # TRIANGLE_STRIP, no NORMAL -> auto-recomputed!
                    }
                ]
            }
        ],
        "materials": [
            {
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.6,
                }
            }
        ],
        "textures": [{"source": 0}],
        "images": [{"uri": data_uri}],
        "buffers": [{"uri": "geom.bin", "byteLength": len(bin_bytes)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 80, "byteStride": 20},
            {"buffer": 0, "byteOffset": 80, "byteLength": 4},
        ],
        "accessors": [
            {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 1, "byteOffset": 0, "componentType": 5121, "count": 4, "type": "SCALAR"},
        ],
    }
    gltf_path = tmp_path / "hier.gltf"
    gltf_path.write_text(json.dumps(gltf_doc), encoding="utf-8")

    draws = load_gltf(gltf_path, device="cpu")
    assert len(draws) == 1
    mesh, model, mat = draws[0]
    assert mesh.num_vertices == 4 and mesh.num_faces == 2
    # Auto-computed outward normals must point along +Z = (0, 0, 1)
    assert torch.allclose(mesh.normals, torch.tensor([[0.0, 0.0, 1.0]] * 4), atol=1e-6)
    # World position of child origin (0, 0, 0) -> (3.0, 2.0, -0.5)
    world_origin = gfx.transform_points(torch.zeros((1, 3)), model)[0]
    assert torch.allclose(world_origin, torch.tensor([3.0, 2.0, -0.5]), atol=1e-5)
    assert mat.albedo_map is not None
    assert float(mat.albedo_map.data[1].mean().item()) > 0.65


def test_radiance_hdr_rle_roundtrip_and_load_hdr_environment(tmp_path: Path) -> None:
    """Verify Radiance `.hdr` RLE round-trip across wide dynamic range and `load_hdr_environment` Split-Sum IBL."""
    h, w = 64, 128
    u = (torch.arange(w, dtype=torch.float32) + 0.5) / float(w)
    v = (torch.arange(h, dtype=torch.float32) + 0.5) / float(h)
    gv, gu = torch.meshgrid(v, u, indexing="ij")
    phi = (gu - 0.5) * (2.0 * math.pi)
    theta = gv * math.pi
    dirs = torch.stack(
        [torch.sin(theta) * torch.cos(phi), torch.cos(theta), torch.sin(theta) * torch.sin(phi)],
        dim=-1,
    )

    sun_expected = gfx.normalize(torch.tensor([0.45, 0.72, -0.53], dtype=torch.float32))
    sun_dot = (dirs * sun_expected).sum(dim=-1).clamp(min=0.0)

    sky_r = 0.15 + 0.45 * (1.0 - gv) + 185.0 * (sun_dot ** 96.0)
    sky_g = 0.28 + 0.52 * (1.0 - gv) + 155.0 * (sun_dot ** 96.0)
    sky_b = 0.65 + 0.35 * (1.0 - gv) + 115.0 * (sun_dot ** 96.0)
    hdr_src = torch.stack([sky_r, sky_g, sky_b], dim=0).contiguous()
    # Inject exact zero pixels and pure single-channel pixels to test zero preservation
    hdr_src[:, 60, 10:18] = 0.0
    hdr_src[0, 58, 20:24] = 0.0
    hdr_src[1, 58, 20:24] = 4.0
    hdr_src[2, 58, 20:24] = 0.0

    hdr_path = write_rgbe_hdr(tmp_path / "studio_sky.hdr", hdr_src)
    assert hdr_path.exists()

    decoded = parse_rgbe_hdr(hdr_path, device="cpu")
    assert decoded.shape == (3, h, w)
    assert torch.isfinite(decoded).all() and bool((decoded >= 0.0).all())
    assert torch.allclose(decoded[:, 60, 10:18], torch.zeros((3, 8)), atol=1e-8)
    assert torch.allclose(decoded[0, 58, 20:24], torch.zeros(4), atol=1e-8)
    assert torch.allclose(decoded[1, 58, 20:24], torch.full((4,), 4.0), atol=1e-5)

    active = hdr_src > 0.05
    rel_err = ((decoded[active] - hdr_src[active]).abs() / hdr_src[active]).max()
    assert float(rel_err.item()) < 0.012, f"Expected < 1.2% max RGBE quantization error, got {float(rel_err):.4f}"

    # Also test small uncompressed (< 8 width) scanline fallback
    tiny_hdr = torch.full((3, 4, 6), 2.0, dtype=torch.float32)
    tiny_path = write_rgbe_hdr(tmp_path / "tiny.hdr", tiny_hdr)
    assert torch.allclose(parse_rgbe_hdr(tiny_path, device="cpu"), tiny_hdr, atol=1e-5)

    # Test load_hdr_environment -> Split-Sum EnvironmentIBL + PBRPipeline rendering on CPU (and MPS if available)
    devs = [torch.device("cpu")]
    if MPS_AVAILABLE:
        devs.append(torch.device("mps"))

    for dev in devs:
        env = load_hdr_environment(hdr_path, device=dev)
        assert isinstance(env, EnvironmentIBL)
        assert env.env_map.shape == (3, h, w)
        assert env.irradiance_map.shape == (3, 32, 64)
        assert env.prefiltered_mips.shape == (5, 3, 64, 128)
        assert env.brdf_lut.shape == (2, 128, 128)
        assert env.env_map.device.type == dev.type

        sun_align = float((env.sun_dir.cpu() * sun_expected).sum().item())
        assert sun_align > 0.985, f"Extracted sun_dir {env.sun_dir.tolist()} missed HDR sun peak (dot={sun_align:.4f})"

        q_dirs = gfx.normalize(torch.tensor([[0.0, 1.0, 0.0], [0.45, 0.72, -0.53]], device=dev))
        assert env.sample_sky(q_dirs).shape == (2, 3)
        assert env.sample_irradiance(q_dirs).shape == (2, 3)
        assert env.sample_prefiltered(q_dirs, torch.tensor([0.1, 0.7], device=dev)).shape == (2, 3)
        assert env.sample_brdf(torch.tensor([0.5, 0.9], device=dev), torch.tensor([0.2, 0.8], device=dev)).shape == (2, 2)

        ball = gfx.Mesh.uv_sphere(radius=0.8, lat_segments=12, lon_segments=16, device=dev)
        chrome = PBRMaterial(albedo=(0.95, 0.95, 0.97), metallic=1.0, roughness=0.12)
        cam = gfx.Camera.create(eye=(0.0, 0.4, 2.5), target=(0.0, 0.0, 0.0), fov_deg=50.0, aspect=1.0, device=dev)
        fb = PBRPipeline()(48, 48, cam, [(ball, None, chrome)], env=env)
        assert torch.isfinite(fb.color).all()
        assert float(fb.color[..., :3].mean().item()) > 0.15
