"""Phase 4 Wave A verification suite for core geometry, math3d, texture wrap/mip/sRGB, shaders, display, and Scene."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch

import torchgfx as gfx
from torchgfx.display import VideoRecorder
from torchgfx.math3d import (
    Camera,
    clip_triangles_homogeneous,
    cofactor_normal_matrix,
    look_at,
    normalize,
    perspective,
    scale,
    transform_homogeneous,
)
from torchgfx.rasterizer import rasterize
from torchgfx.resources import (
    Framebuffer,
    Mesh,
    Texture2D,
    linear_to_srgb,
    sample2d,
    srgb_to_linear,
)
from torchgfx.scene import (
    PointLight,
    Scene,
    SceneInstance,
    SpotLight,
    clear_caches,
    register_cache_cleaner,
)
from torchgfx.shader import BlinnPhongShader, NeuralMaterialShader, Shader, UnlitShader
from torchgfx.shadows import OrthographicCamera


def _devices() -> list[str]:
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    return devs


@pytest.mark.parametrize("dev", _devices())
def test_uv_sphere_outward_ccw_clean_poles_and_front_depth(dev: str) -> None:
    """uv_sphere must have 0 zero-area pole faces, outward CCW normals, and front depth ~2.0 under back-face culling."""
    sphere = Mesh.uv_sphere(radius=1.0, lat_segments=24, lon_segments=36, device=dev)

    v0 = sphere.vertices[sphere.faces[:, 0]]
    v1 = sphere.vertices[sphere.faces[:, 1]]
    v2 = sphere.vertices[sphere.faces[:, 2]]
    cross_n = torch.linalg.cross(v1 - v0, v2 - v0)
    areas = 0.5 * torch.linalg.vector_norm(cross_n, dim=-1)

    assert int((areas <= 1e-7).sum().item()) == 0, "uv_sphere emitted degenerate zero-area pole triangles"

    geom_n = normalize(cross_n)
    vtx_n = normalize(sphere.normals[sphere.faces].mean(dim=1))
    dots = (geom_n * vtx_n).sum(dim=-1)
    assert float(dots.min().item()) > 0.99, f"Expected outward CCW faces (dot > 0.99), got min={dots.min().item():.4f}"

    # Render from z=3 looking at origin with backface culling enabled: front pole is at z=+1 -> linear depth = 2.0
    cam = Camera.create(eye=(0.0, 0.0, 3.0), target=(0.0, 0.0, 0.0), near=0.2, far=20.0, aspect=1.0, device=dev)
    pipe = gfx.RasterPipeline(shader=UnlitShader(), cull="back", mode="hard")
    fb = Framebuffer.create(65, 65, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev)
    fb = pipe(fb, mesh=sphere, mvp=cam.mvp(), base_color=(1.0, 1.0, 1.0))

    center_lin = float(cam.linearize_depth(fb.depth[32, 32]).item())
    assert abs(center_lin - 2.0) < 0.03, f"Expected front hemisphere linear depth ~2.0, got {center_lin:.4f}"


def test_mesh_revision_monotonic() -> None:
    """Mesh.revision must increase monotonically across creation, recompute_normals, to(), and bump_revision()."""
    m1 = Mesh.cube(device="cpu")
    m2 = Mesh.cube(device="cpu")
    assert m2.revision > m1.revision

    r_before = m2.revision
    r_bumped = m2.bump_revision()
    assert r_bumped > r_before and m2.revision == r_bumped

    m3 = m2.recompute_normals()
    assert m3.revision > m2.revision


@pytest.mark.parametrize("dev", _devices())
def test_look_at_collinear_up_fallback(dev: str) -> None:
    """Top-down and bottom-up cameras collinear with `up` must produce valid SO(3) view matrices and finite grads."""
    for eye_pt, up_pt in [
        ((0.0, 5.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.0, -5.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.0, 0.0, 5.0), (0.0, 0.0, -1.0)),
    ]:
        v_fast = look_at(eye_pt, (0.0, 0.0, 0.0), up_pt, device=dev)
        assert torch.isfinite(v_fast).all()
        rot = v_fast[:3, :3].cpu()
        assert torch.allclose(rot @ rot.T, torch.eye(3), atol=1e-5)
        assert abs(float(torch.linalg.det(rot).item()) - 1.0) < 1e-5

        eye_grad = torch.tensor(eye_pt, dtype=torch.float32, device=dev, requires_grad=True)
        v_grad = look_at(eye_grad, (0.0, 0.0, 0.0), up_pt)
        assert torch.allclose(v_grad.detach(), v_fast, atol=1e-5)
        v_grad.sum().backward()
        assert eye_grad.grad is not None and torch.isfinite(eye_grad.grad).all()


@pytest.mark.parametrize("dev", _devices())
def test_camera_vp_cache_gc_safety_inplace_fov_and_is_ortho(dev: str) -> None:
    """Camera.vp cache must never return stale matrices across GC object reuse or in-place Tensor mutations."""
    cam = Camera.create(eye=(0.0, 1.0, 4.0), target=(0.0, 0.0, 0.0), aspect=1.0, device=dev)
    assert cam.is_ortho is False

    ortho = OrthographicCamera.create(eye=(0.0, 5.0, 5.0), target=(0.0, 0.0, 0.0), device=dev)
    ortho.ortho_extent = 4.0
    assert ortho.is_ortho is True

    # 300 ephemeral tensor reassignments force CPython PyObject* address reuse if not retained safely
    for i in range(300):
        x = float(i) * 0.05 - 5.0
        cam.eye = torch.tensor([x, 1.2, 4.0], dtype=torch.float32, device=dev)
        expected = perspective(cam.fov_y, cam.aspect, cam.near, cam.far, device=dev) @ look_at(
            cam.eye, cam.target, cam.up, device=dev
        )
        assert torch.allclose(cam.vp, expected, atol=1e-5)

    # In-place mutation of cam.eye and Tensor cam.fov_y.fill_()
    vp_prev = cam.vp.clone()
    cam.eye[0] = 9.25
    assert not torch.allclose(cam.vp, vp_prev)

    cam.fov_y = torch.tensor(0.75, dtype=torch.float32, device=dev)  # type: ignore[assignment]
    vp_fov1 = cam.vp.clone()
    cam.fov_y.fill_(1.25)  # type: ignore[union-attr]
    vp_fov2 = cam.vp
    assert not torch.allclose(vp_fov1, vp_fov2)
    expected_fov2 = perspective(1.25, cam.aspect, cam.near, cam.far, device=dev) @ cam.view
    assert torch.allclose(vp_fov2, expected_fov2, atol=1e-5)

    # Integer fov_y in generate_rays
    cam.fov_y = 1  # type: ignore[assignment]
    ro, rd, uv = cam.generate_rays(8, 8)
    assert ro.shape == (8, 8, 3) and rd.shape == (8, 8, 3) and uv.shape == (8, 8, 2)


@pytest.mark.parametrize("dev", _devices())
def test_seamless_repeat_wrap_mip_cache_and_piecewise_srgb(dev: str, tmp_path: Path) -> None:
    """wrap='repeat' must interpolate smoothly across u=0.999<->0.001, clamp high mip_level, and round-trip sRGB."""
    # 1x4 horizontal ramp: col 0 = 0.0, col 1 = 0.333, col 2 = 0.667, col 3 = 1.0
    row = torch.linspace(0.0, 1.0, 4, device=dev).view(1, 1, 4).expand(3, 4, 4).clone()
    tex = Texture2D(row, trainable=True)

    uv_seam = torch.tensor([[0.999, 0.5], [0.001, 0.5]], dtype=torch.float32, device=dev, requires_grad=True)
    sampled = sample2d(tex, uv_seam, mode="bilinear", wrap="repeat")
    # Across u=1.0/0.0 seam, col 3 (1.0) and col 0 (0.0) meet at 0.5!
    assert abs(float(sampled[0, 0].item()) - 0.5) < 0.03
    assert abs(float(sampled[1, 0].item()) - 0.5) < 0.03
    assert abs(float((sampled[0, 0] - sampled[1, 0]).item())) < 0.02

    (sampled.sum()).backward()
    assert uv_seam.grad is not None and torch.isfinite(uv_seam.grad).all()
    assert tex.data.grad is not None and float(tex.data.grad.abs().sum().item()) > 0.0

    # High mip_level clamping & non-grad mipmap cache identity
    static_tex = Texture2D.checkerboard(32, 32, trainable=False, device=dev)
    m_a = static_tex.mipmaps(5)
    m_b = static_tex.mipmaps(5)
    assert m_a is m_b
    s_high = sample2d(static_tex, torch.tensor([[0.5, 0.5]], device=dev), mip_level=99)
    assert s_high.shape == (1, 3) and torch.isfinite(s_high).all()

    # Exact IEC 61966-2-1 piecewise sRGB round-trip + autograd at 0.0
    vals = torch.tensor([0.0, 0.02, 0.04045, 0.25, 0.5, 0.85, 1.0], device=dev, requires_grad=True)
    lin = srgb_to_linear(vals)
    rec = linear_to_srgb(lin)
    assert torch.allclose(rec, vals, atol=1e-6)
    assert abs(float(lin[1].item()) - (0.02 / 12.92)) < 1e-7
    assert abs(float(lin[4].item()) - (((0.5 + 0.055) / 1.055) ** 2.4)) < 1e-6
    rec.sum().backward()
    assert vals.grad is not None and torch.isfinite(vals.grad).all()

    # Texture2D.from_file is_data & flip_green
    png_path = tmp_path / "norm.png"
    raw_u8 = np.zeros((4, 4, 4), dtype=np.uint8)
    raw_u8[..., 0] = 128
    raw_u8[..., 1] = 64
    raw_u8[..., 2] = 255
    raw_u8[..., 3] = 255
    Image.fromarray(raw_u8, mode="RGBA").save(png_path)

    loaded_data = Texture2D.from_file(png_path, is_data=True, flip_green=True, device=dev)
    assert abs(float(loaded_data.data[0, 0, 0].item()) - (128.0 / 255.0)) < 1e-5
    assert abs(float(loaded_data.data[1, 0, 0].item()) - (1.0 - 64.0 / 255.0)) < 1e-5


def test_from_obj_negative_vt_vn_and_missing_normal_recompute(tmp_path: Path) -> None:
    """Mesh.from_obj must resolve negative vt/vn indices and recompute normals if any face omits vn."""
    obj_neg = tmp_path / "neg.obj"
    obj_neg.write_text(
        "\n".join(
            [
                "v -1.0 0.0 0.0",
                "v  1.0 0.0 0.0",
                "v  0.0 1.0 0.0",
                "vt 0.1 0.2",
                "vt 0.9 0.2",
                "vt 0.5 0.8",
                "vn 0.0 0.0 1.0",
                "vn 0.0 0.0 1.0",
                "vn 0.0 0.0 1.0",
                "f -3/-3/-3 -2/-2/-2 -1/-1/-1",
            ]
        ),
        encoding="utf-8",
    )
    m_neg = Mesh.from_obj(obj_neg, device="cpu")
    assert m_neg.num_faces == 1
    assert torch.allclose(m_neg.uvs[0], torch.tensor([0.1, 0.2]), atol=1e-6)
    assert torch.allclose(m_neg.normals[0], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)

    # Partial missing vn on second face -> must recompute normals to +Z instead of fallback +Y
    obj_partial = tmp_path / "partial.obj"
    obj_partial.write_text(
        "\n".join(
            [
                "v 0.0 0.0 0.0",
                "v 1.0 0.0 0.0",
                "v 1.0 1.0 0.0",
                "v 0.0 1.0 0.0",
                "vn 0.0 0.0 1.0",
                "f 1//1 2//1 3//1",
                "f 1 3 4",
            ]
        ),
        encoding="utf-8",
    )
    m_part = Mesh.from_obj(obj_partial, device="cpu")
    assert torch.allclose(m_part.normals, torch.tensor([[0.0, 0.0, 1.0]] * m_part.num_vertices), atol=1e-5)


@pytest.mark.parametrize("dev", _devices())
def test_shader_tensor_uniform_autograd_and_cofactor_normals(dev: str) -> None:
    """Scalar Tensor uniforms must retain autograd, and cofactor_normal_matrix must handle mirror & singular scales."""
    assert Shader().metal_shader_type() is None
    assert UnlitShader().metal_shader_type() == 0
    assert BlinnPhongShader().metal_shader_type() == 1

    class CustomUnlit(UnlitShader):
        pass

    assert CustomUnlit().metal_shader_type() is None

    # Differentiable scalar Tensor uniforms (alpha, shininess, specular_strength, rim_strength)
    cube = Mesh.cube(size=1.2, device=dev)
    cam = Camera.create(eye=(0.0, 0.8, 3.2), target=(0.0, 0.0, 0.0), aspect=1.0, device=dev)
    alpha = torch.tensor(0.65, dtype=torch.float32, device=dev, requires_grad=True)
    shininess = torch.tensor(28.0, dtype=torch.float32, device=dev, requires_grad=True)

    bp = BlinnPhongShader()
    clip, varyings = bp.vertex(cube, mvp=cam.mvp())
    # Include fragments facing toward and away from light so ndoth==0 pixels are exercised too!
    rgba = bp.fragment(
        varyings,
        camera_pos=cam.eye,
        alpha=alpha,
        shininess=shininess,
    )
    loss = rgba[:, :3].mean() + rgba[:, 3].mean()
    loss.backward()
    assert alpha.grad is not None and abs(float(alpha.grad.item()) - 1.0) < 1e-5
    assert shininess.grad is not None and torch.isfinite(shininess.grad).all()

    # Non-uniform scale normal perpendicularity
    m_nonuni = scale((2.0, 0.5, 1.0), device=dev)
    n_mat = cofactor_normal_matrix(m_nonuni)
    local_n = normalize(torch.tensor([[1.0, 1.0, 0.0]], device=dev))
    local_t = torch.tensor([[1.0, -1.0, 0.0]], device=dev)
    world_n = normalize(local_n @ n_mat.T)
    world_t = local_t @ m_nonuni[:3, :3].T
    assert abs(float((world_n * world_t).sum().item())) < 1e-5

    # Mirrored scale((-1, 1, 1)) (det = -1 < 0) must flip +X normal to -X
    m_mirror = scale((-1.0, 1.0, 1.0), device=dev)
    single_v = Mesh(
        vertices=torch.tensor([[1.0, 0.0, 0.0]], device=dev),
        faces=torch.tensor([[0, 0, 0]], dtype=torch.int64, device=dev),
        normals=torch.tensor([[1.0, 0.0, 0.0]], device=dev),
        uvs=torch.tensor([[0.0, 0.0]], device=dev),
    )
    _, var_bp = bp.vertex(single_v, mvp=cam.mvp(m_mirror), model=m_mirror)
    assert torch.allclose(var_bp["world_normal"], torch.tensor([[-1.0, 0.0, 0.0]], device=dev), atol=1e-5)

    nm_shader = NeuralMaterialShader().to(dev)
    _, var_nm = nm_shader.vertex(single_v, mvp=cam.mvp(m_mirror), model=m_mirror)
    assert torch.allclose(var_nm["world_normal"], torch.tensor([[-1.0, 0.0, 0.0]], device=dev), atol=1e-5)

    # Singular scale((1, 0, 1)) must not crash
    m_sing = scale((1.0, 0.0, 1.0), device=dev)
    up_v = Mesh(
        vertices=torch.tensor([[0.0, 1.0, 0.0]], device=dev),
        faces=torch.tensor([[0, 0, 0]], dtype=torch.int64, device=dev),
        normals=torch.tensor([[0.0, 1.0, 0.0]], device=dev),
        uvs=torch.tensor([[0.0, 0.0]], device=dev),
    )
    _, var_sing = bp.vertex(up_v, mvp=cam.mvp(m_sing), model=m_sing)
    assert torch.isfinite(var_sing["world_normal"]).all()
    assert torch.allclose(var_sing["world_normal"], torch.tensor([[0.0, 1.0, 0.0]], device=dev), atol=1e-5)


@pytest.mark.parametrize("dev", _devices())
def test_clip_triangles_homogeneous_200x200_floor_and_autograd(dev: str) -> None:
    """Clipping a 200x200 floor from eye=(0, 0.5, 0) must yield ~0.5 lower-screen coverage and preserve autograd."""
    floor = Mesh.plane(width=200.0, depth=200.0, device=dev)
    cam = Camera.create(
        eye=(0.0, 0.5, 0.0),
        target=(0.0, 0.5, -10.0),
        fov_deg=60.0,
        aspect=1.0,
        near=0.1,
        far=150.0,
        device=dev,
    )

    # Zero-copy fast path check when all vertices are strictly in front
    front_cube = Mesh.cube(size=1.0, device=dev)
    front_clip = transform_homogeneous(
        front_cube.vertices,
        cam.mvp(gfx.translate((0.0, 0.5, -4.0), device=dev)),
    )
    fc_out, ff_out, _ = clip_triangles_homogeneous(front_clip, front_cube.faces)
    assert fc_out is front_clip and ff_out is front_cube.faces

    # Straddling 200x200 floor (z in [-100, +100], camera at z=0 looking -Z)
    verts = floor.vertices.clone().requires_grad_(True)
    uvs = floor.uvs.clone().requires_grad_(True)
    raw_clip = transform_homogeneous(verts, cam.vp)
    assert bool((raw_clip[:, 2] < 0.0).any())

    c_pos, c_faces, c_var = clip_triangles_homogeneous(raw_clip, floor.faces, {"uv": uvs})
    assert c_faces.shape[0] >= 2
    used = c_faces.reshape(-1)
    assert bool((c_pos[used, 2] >= -1e-7).all())
    assert bool((c_pos[used, 3] >= cam.near - 1e-4).all())

    # Rasterize the clipped triangles directly via PyTorch tile rasterizer to verify ~0.5 screen coverage!
    fb = Framebuffer.create(64, 64, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev)
    fb_out = rasterize(
        fb=fb,
        clip_pos=c_pos,
        faces=c_faces,
        varyings=c_var,
        fragment_fn=lambda v: torch.cat(
            [v["uv"], torch.ones((v["uv"].shape[0], 2), dtype=torch.float32, device=dev)],
            dim=-1,
        ),
        cull="back",
        mode="hard",
    )
    coverage = float((fb_out.depth < 1.0).to(torch.float32).mean().item())
    assert 0.42 <= coverage <= 0.56, f"Expected ~0.5 floor horizon coverage, got {coverage:.3f}"

    loss = c_pos[used].sum() + c_var["uv"][used].sum()
    loss.backward()
    assert verts.grad is not None and torch.isfinite(verts.grad).all()
    assert uvs.grad is not None and float(uvs.grad.abs().sum().item()) > 0.0


def test_odd_dimension_video_recorder_and_scene_api(tmp_path: Path) -> None:
    """VideoRecorder must encode odd 129x97 yuv420p MP4s cleanly, and Scene/clear_caches must operate cleanly."""
    mp4_path = tmp_path / "odd_129x97.mp4"
    fb = Framebuffer.create(129, 97, clear_color=(0.2, 0.5, 0.8, 1.0), device="cpu")
    with VideoRecorder(mp4_path, width=129, height=97, fps=24) as rec:
        for _ in range(6):
            rec.write_frame(fb)
    assert mp4_path.exists() and mp4_path.stat().st_size > 200

    # Scene + PointLight + SpotLight + cache cleaner registry
    cube = Mesh.cube(device="cpu")
    scene = Scene(
        instances=[(cube, gfx.translate((1.0, 0.0, 0.0), device="cpu"), None)],
        point_lights=[PointLight(position=(0.0, 2.0, 0.0), intensity=5.0, range=10.0)],
        spot_lights=[SpotLight(position=(0.0, 4.0, 0.0), direction=(0.0, -1.0, 0.0))],
    )
    assert len(scene) == 1
    assert isinstance(scene.instances[0], SceneInstance)
    scene.add(Mesh.uv_sphere(device="cpu"), name="orb")
    assert len(scene) == 2
    assert len(scene.to_render_tuples()) == 2
    assert len(scene.shadow_casters()) == 2

    scene_cpu = scene.to("cpu")
    assert len(scene_cpu.point_lights) == 1 and len(scene_cpu.spot_lights) == 1

    cleaned = {"count": 0}

    def _my_cleaner() -> None:
        cleaned["count"] += 1

    register_cache_cleaner(_my_cleaner)
    register_cache_cleaner(_my_cleaner)  # idempotent registration
    clear_caches()
    assert cleaned["count"] == 1
