"""Parity, culling, occlusion, and autograd tests for the MPS Metal Visibility Buffer rasterizer."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import pytest
import torch

import torchgfx as gfx
from torchgfx.metal_kernels import clear_metal_caches, metal_enabled, metal_rasterize_vis

MPS_AVAILABLE = torch.backends.mps.is_available()


def _render_multi_mesh_scene(
    device: torch.device | str,
    use_metal: bool,
    width: int = 160,
    height: int = 120,
    cull: str = "back",
) -> gfx.Framebuffer:
    dev = torch.device(device)
    cpu_dev = torch.device("cpu")
    cam_cpu = gfx.Camera.create(
        eye=(0.4, 1.35, 3.7),
        target=(0.0, -0.05, 0.0),
        fov_deg=48.0,
        aspect=width / float(height),
        device=cpu_dev,
    )
    torus_cpu = gfx.Mesh.torus(major_r=1.25, minor_r=0.25, major_segments=36, minor_segments=18, device=cpu_dev)
    cube_cpu = gfx.Mesh.cube(size=0.65, device=cpu_dev)
    uv_tex = gfx.Texture2D(gfx.Texture2D.uv_grid(128, 128, cells=8, device=cpu_dev).data.to(dev))
    checker_tex = gfx.Texture2D(gfx.Texture2D.checkerboard(64, 64, tiles=4, device=cpu_dev).data.to(dev))
    shader = gfx.BlinnPhongShader(shininess=48.0)
    light_dir = gfx.normalize(torch.tensor([0.55, 0.78, 0.45], dtype=torch.float32, device=cpu_dev)).to(dev)
    cam_eye = cam_cpu.eye.to(dev)

    fb = gfx.Framebuffer.create(width, height, clear_color=(0.04, 0.05, 0.10, 1.0), device=dev)

    draws = [
        (
            torus_cpu,
            gfx.rotate_axis_angle((0.0, 1.0, 0.0), 0.72, device=cpu_dev)
            @ gfx.rotate_axis_angle((1.0, 0.0, 0.3), 0.58, device=cpu_dev),
            uv_tex,
            None,
        ),
        # Closer cube partially occluding torus
        (
            cube_cpu,
            gfx.translate((0.25, 0.10, 1.15), device=cpu_dev)
            @ gfx.rotate_axis_angle((1.0, 1.0, 0.0), 0.95, device=cpu_dev),
            checker_tex,
            (0.35, 0.15, 0.25),
        ),
        # Farther cube partially occluded behind torus and near cube
        (
            cube_cpu,
            gfx.translate((0.15, 0.05, -0.95), device=cpu_dev)
            @ gfx.rotate_axis_angle((0.0, 1.0, 1.0), 0.45, device=cpu_dev),
            checker_tex,
            (0.10, 0.30, 0.45),
        ),
    ]

    for mesh_cpu, model_cpu, tex, emission in draws:
        clip_cpu, var_cpu = shader.vertex(mesh_cpu, mvp=cam_cpu.mvp(model_cpu), model=model_cpu)
        clip_pos = clip_cpu.to(dev)
        varyings = {k: v.to(dev) for k, v in var_cpu.items()}
        faces = mesh_cpu.faces.to(dev)
        uniforms: dict[str, object] = {
            "albedo_tex": tex,
            "light_dir": light_dir,
            "camera_pos": cam_eye,
        }
        if emission is not None:
            uniforms["emission"] = emission
        fb = gfx.rasterize(
            fb=fb,
            clip_pos=clip_pos,
            faces=faces,
            varyings=varyings,
            fragment_fn=lambda v, u=uniforms: shader.fragment(v, **u),
            cull=cull,  # type: ignore[arg-type]
            mode="hard",
            use_metal=use_metal,
        )
    return fb


def test_cpu_fallback_with_use_metal_true() -> None:
    """Calling rasterize(..., use_metal=True) on CPU must cleanly execute the pure-PyTorch path."""
    fb_true = _render_multi_mesh_scene("cpu", use_metal=True, width=80, height=60)
    fb_false = _render_multi_mesh_scene("cpu", use_metal=False, width=80, height=60)
    assert fb_true.vis_tri_id is not None and fb_false.vis_tri_id is not None
    assert torch.equal(fb_true.vis_tri_id, fb_false.vis_tri_id)
    assert torch.allclose(fb_true.depth, fb_false.depth, atol=1e-6)
    assert torch.allclose(fb_true.color, fb_false.color, atol=1e-6)


@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS Metal backend unavailable")
@pytest.mark.parametrize("cull_mode", ["back", "front", "none"])
def test_metal_multi_mesh_parity_mps_and_cpu(cull_mode: str) -> None:
    """Verify exact vis_tri_id, depth, and color parity across use_metal=True (MPS) vs False (MPS & CPU)."""
    # Use non-multiple-of-16 dimensions (149x107) to exercise partial border 16x16 threadgroups too
    w, h = 149, 107
    fb_metal = _render_multi_mesh_scene("mps", use_metal=True, width=w, height=h, cull=cull_mode)
    fb_mps_py = _render_multi_mesh_scene("mps", use_metal=False, width=w, height=h, cull=cull_mode)
    fb_cpu_py = _render_multi_mesh_scene("cpu", use_metal=False, width=w, height=h, cull=cull_mode)

    assert fb_metal.vis_tri_id is not None
    assert fb_mps_py.vis_tri_id is not None
    assert fb_cpu_py.vis_tri_id is not None

    # Exact Visibility Buffer parity against MPS pure-PyTorch & CPU pure-PyTorch
    assert torch.equal(fb_metal.vis_tri_id.cpu(), fb_mps_py.vis_tri_id.cpu())
    assert torch.equal(fb_metal.vis_tri_id.cpu(), fb_cpu_py.vis_tri_id.cpu())

    assert torch.allclose(fb_metal.depth.cpu(), fb_mps_py.depth.cpu(), atol=1e-4)
    assert torch.allclose(fb_metal.depth.cpu(), fb_cpu_py.depth.cpu(), atol=1e-4)

    assert torch.allclose(fb_metal.color.cpu(), fb_mps_py.color.cpu(), atol=1e-4)
    assert torch.allclose(fb_metal.color.cpu(), fb_cpu_py.color.cpu(), atol=1e-4)


@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS Metal backend unavailable")
def test_metal_fully_occluded_and_custom_shader_parity() -> None:
    """Verify fully occluded draw calls preserve vis_tri_id and custom fragment_fn closures match."""
    dev = torch.device("mps")
    cam = gfx.Camera.create(eye=(0.0, 0.0, 4.0), target=(0.0, 0.0, 0.0), aspect=1.0, device=dev)
    cube = gfx.Mesh.cube(size=1.2, device=dev)
    near_m = gfx.translate((0.0, 0.0, 0.8), device=dev)
    far_m = gfx.translate((0.0, 0.0, -0.8), device=dev)

    pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), cull="back", mode="hard")

    with metal_enabled(True):
        fb_m = gfx.Framebuffer.create(64, 64, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev)
        fb_m = pipe(fb_m, mesh=cube, mvp=cam.mvp(near_m), base_color=(1.0, 0.0, 0.0))
        fb_m = pipe(fb_m, mesh=cube, mvp=cam.mvp(far_m), base_color=(0.0, 0.0, 1.0))

    with metal_enabled(False):
        fb_r = gfx.Framebuffer.create(64, 64, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev)
        fb_r = pipe(fb_r, mesh=cube, mvp=cam.mvp(near_m), base_color=(1.0, 0.0, 0.0))
        fb_r = pipe(fb_r, mesh=cube, mvp=cam.mvp(far_m), base_color=(0.0, 0.0, 1.0))

    assert fb_m.vis_tri_id is not None and fb_r.vis_tri_id is not None
    assert torch.equal(fb_m.vis_tri_id, fb_r.vis_tri_id)
    assert torch.allclose(fb_m.depth, fb_r.depth, atol=1e-5)
    assert torch.allclose(fb_m.color, fb_r.color, atol=1e-4)

    # Custom Python fragment_fn path
    clip_pos = gfx.transform_homogeneous(cube.vertices, cam.mvp(near_m))
    varyings = {"uv": cube.uvs, "normal": cube.normals}
    custom_fn = lambda v: torch.cat([v["uv"], 0.5 * v["normal"][:, 2:3] + 0.5], dim=-1)

    fb_custom_m = gfx.rasterize(
        gfx.Framebuffer.create(64, 64, device=dev),
        clip_pos=clip_pos,
        faces=cube.faces,
        varyings=varyings,
        fragment_fn=custom_fn,
        use_metal=True,
    )
    fb_custom_r = gfx.rasterize(
        gfx.Framebuffer.create(64, 64, device=dev),
        clip_pos=clip_pos,
        faces=cube.faces,
        varyings=varyings,
        fragment_fn=custom_fn,
        use_metal=False,
    )
    assert torch.equal(fb_custom_m.vis_tri_id, fb_custom_r.vis_tri_id)
    assert torch.allclose(fb_custom_m.color, fb_custom_r.color, atol=1e-4)


@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS Metal backend unavailable")
def test_metal_trainable_texture2d_and_vertex_autograd() -> None:
    """Verify non-zero .backward() gradients on Texture2D(trainable=True) & clip_pos on MPS with use_metal=True."""
    dev = torch.device("mps")
    cam = gfx.Camera.create(eye=(0.0, 0.0, 3.2), target=(0.0, 0.0, 0.0), aspect=1.0, device=dev)
    cube = gfx.Mesh.cube(size=1.3, device=dev)
    model = gfx.rotate_axis_angle((0.3, 1.0, 0.2), 0.5, device=dev)
    mvp = cam.mvp(model)

    # 1. Trainable Texture2D gradient check & parity against pure-PyTorch
    tex_metal = gfx.Texture2D.checkerboard(32, 32, trainable=True, device=dev)
    tex_ref = gfx.Texture2D(tex_metal.data.detach().clone(), trainable=True)

    shader = gfx.UnlitShader()
    clip_m, var_m = shader.vertex(cube, mvp=mvp)
    fb_m = gfx.rasterize(
        gfx.Framebuffer.create(64, 64, device=dev),
        clip_pos=clip_m,
        faces=cube.faces,
        varyings=var_m,
        fragment_fn=lambda v: shader.fragment(v, albedo_tex=tex_metal),
        mode="hard",
        use_metal=True,
    )
    loss_m = (fb_m.color[..., :3] ** 2).mean()
    loss_m.backward()

    clip_r, var_r = shader.vertex(cube, mvp=mvp)
    fb_r = gfx.rasterize(
        gfx.Framebuffer.create(64, 64, device=dev),
        clip_pos=clip_r,
        faces=cube.faces,
        varyings=var_r,
        fragment_fn=lambda v: shader.fragment(v, albedo_tex=tex_ref),
        mode="hard",
        use_metal=False,
    )
    loss_r = (fb_r.color[..., :3] ** 2).mean()
    loss_r.backward()

    assert tex_metal.data.grad is not None
    assert tex_ref.data.grad is not None
    assert torch.isfinite(tex_metal.data.grad).all()
    assert tex_metal.data.grad.abs().sum().item() > 0.0
    assert torch.allclose(tex_metal.data.grad, tex_ref.data.grad, atol=1e-4)

    # 2. Interior vertex clip_pos autograd check
    verts_m = cube.vertices.detach().clone().requires_grad_(True)
    verts_r = cube.vertices.detach().clone().requires_grad_(True)
    tex_fixed = gfx.Texture2D.uv_grid(32, 32, trainable=False, device=dev)

    fb_vm = gfx.rasterize(
        gfx.Framebuffer.create(64, 64, device=dev),
        clip_pos=gfx.transform_homogeneous(verts_m, mvp),
        faces=cube.faces,
        varyings={"uv": cube.uvs},
        fragment_fn=lambda v: shader.fragment(v, albedo_tex=tex_fixed),
        mode="hard",
        use_metal=True,
    )
    (fb_vm.color[..., :3].mean() + fb_vm.depth.mean()).backward()

    fb_vr = gfx.rasterize(
        gfx.Framebuffer.create(64, 64, device=dev),
        clip_pos=gfx.transform_homogeneous(verts_r, mvp),
        faces=cube.faces,
        varyings={"uv": cube.uvs},
        fragment_fn=lambda v: shader.fragment(v, albedo_tex=tex_fixed),
        mode="hard",
        use_metal=False,
    )
    (fb_vr.color[..., :3].mean() + fb_vr.depth.mean()).backward()

    assert verts_m.grad is not None and verts_r.grad is not None
    assert verts_m.grad.abs().sum().item() > 0.0
    assert torch.allclose(verts_m.grad, verts_r.grad, atol=1e-4)


@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS Metal backend unavailable")
def test_metal_alpha_blend_and_depth_flags_parity() -> None:
    """Verify alpha blending, depth_write=False, and depth_test=False match pure-PyTorch on MPS."""
    dev = torch.device("mps")
    cam = gfx.Camera.create(eye=(0.0, 0.0, 3.6), target=(0.0, 0.0, 0.0), aspect=1.0, device=dev)
    cube = gfx.Mesh.cube(size=1.1, device=dev)
    shader = gfx.UnlitShader()

    far_m = gfx.translate((0.15, -0.1, -0.5), device=dev)
    near_m = gfx.translate((-0.15, 0.1, 0.6), device=dev)

    def run_pass(flag: bool) -> gfx.Framebuffer:
        fb = gfx.Framebuffer.create(80, 80, clear_color=(0.05, 0.08, 0.12, 1.0), device=dev)
        c1, v1 = shader.vertex(cube, mvp=cam.mvp(far_m))
        fb = gfx.rasterize(
            fb,
            c1,
            cube.faces,
            v1,
            fragment_fn=lambda v: shader.fragment(v, base_color=(0.2, 0.7, 1.0)),
            use_metal=flag,
        )
        c2, v2 = shader.vertex(cube, mvp=cam.mvp(near_m))
        fb = gfx.rasterize(
            fb,
            c2,
            cube.faces,
            v2,
            fragment_fn=lambda v: shader.fragment(v, base_color=(1.0, 0.3, 0.2), alpha=0.45),
            blend="alpha",
            depth_write=False,
            use_metal=flag,
        )
        return fb

    fb_metal = run_pass(True)
    fb_ref = run_pass(False)
    assert fb_metal.vis_tri_id is not None and fb_ref.vis_tri_id is not None
    assert torch.equal(fb_metal.vis_tri_id, fb_ref.vis_tri_id)
    assert torch.allclose(fb_metal.depth, fb_ref.depth, atol=1e-5)
    assert torch.allclose(fb_metal.color, fb_ref.color, atol=1e-4)


def _load_hybrid_scene_module():
    path = Path(__file__).resolve().parent.parent / "examples" / "01_hybrid_scene.py"
    spec = importlib.util.spec_from_file_location("hybrid_scene_01", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mode4_linearized_depth_non_black() -> None:
    """Verify Mode #4 (mode='depth') linearizes perspective NDC depth into a bright, non-black colormap."""
    mod = _load_hybrid_scene_module()
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    graph = mod.HybridSceneGraph(device=dev)
    fb = graph.render_frame(160, 104, anim_t=0.8, mode="depth")

    rgb = fb.color[..., :3]
    fg_mask = fb.depth < 0.9999
    bg_mask = ~fg_mask

    assert int(fg_mask.sum().item()) > 1000
    assert int(bg_mask.sum().item()) > 500

    fg_lum = rgb[fg_mask].mean(dim=-1)
    assert float(fg_lum.mean().item()) > 0.30, "Foreground linearized depth must be bright, not crushed to black!"
    assert float(rgb[fg_mask].max().item()) > 0.80
    assert float(fg_lum.std().item()) > 0.12, "Foreground depth colormap must show clear near-to-far contrast!"

    bg_expected = torch.tensor([0.03, 0.04, 0.07], dtype=torch.float32, device=dev)
    assert torch.allclose(rgb[bg_mask], bg_expected.expand_as(rgb[bg_mask]), atol=1e-4)

    # Regression check (#22): zero grazing-ray sky holes anywhere below the horizon (lower 65% of frame)
    lower_half_depth = fb.depth[int(fb.height * 0.35) :, :]
    assert bool((lower_half_depth < 0.9999).all().item()), "Grazing silhouette rays must not leave sky-depth holes!"


@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS Metal backend unavailable")
def test_metal_depth_only_shader_parity() -> None:
    """Verify DepthOnlyShader Metal fast path matches pure-PyTorch on orthographic & perspective draws."""
    dev = torch.device("mps")
    pipe = gfx.RasterPipeline(shader=gfx.DepthOnlyShader(), cull="back", mode="hard")
    torus = gfx.Mesh.torus(major_r=1.1, minor_r=0.25, major_segments=28, minor_segments=14, device=dev)
    cube = gfx.Mesh.cube(size=0.8, device=dev)

    light = gfx.DirectionalShadowLight(light_dir=(0.5, 0.8, 0.4), ortho_extent=2.5, distance=5.0, near=0.5, far=12.0, device=dev)
    cam = gfx.Camera.create(eye=(0.4, 1.2, 3.4), target=(0.0, 0.0, 0.0), aspect=1.0, device=dev)
    near_m = gfx.translate((0.0, 0.0, 0.8), device=dev)
    far_m = gfx.translate((0.0, 0.0, -1.2), device=dev)

    for mvp_a, mvp_b in [(light.mvp(near_m), light.mvp(far_m)), (cam.mvp(near_m), cam.mvp(far_m))]:
        with metal_enabled(True):
            fb_m = gfx.Framebuffer.create(128, 128, clear_color=(1.0, 1.0, 1.0, 1.0), device=dev)
            fb_m = pipe(fb_m, mesh=torus, mvp=mvp_a)
            fb_m = pipe(fb_m, mesh=cube, mvp=mvp_a)
            fb_m = pipe(fb_m, mesh=cube, mvp=mvp_b)

        with metal_enabled(False):
            fb_r = gfx.Framebuffer.create(128, 128, clear_color=(1.0, 1.0, 1.0, 1.0), device=dev)
            fb_r = pipe(fb_r, mesh=torus, mvp=mvp_a)
            fb_r = pipe(fb_r, mesh=cube, mvp=mvp_a)
            fb_r = pipe(fb_r, mesh=cube, mvp=mvp_b)

        assert fb_m.vis_tri_id is not None and fb_r.vis_tri_id is not None
        assert torch.equal(fb_m.vis_tri_id, fb_r.vis_tri_id)
        assert torch.allclose(fb_m.depth, fb_r.depth, atol=1e-5)
        assert torch.allclose(fb_m.color, fb_r.color, atol=1e-4)


@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS Metal backend unavailable")
@pytest.mark.parametrize("pcf_radius", [0, 1])
def test_metal_shadowed_blinn_phong_pcf_parity_and_autograd(pcf_radius: int) -> None:
    """Verify ShadowedBlinnPhongShader PCF Metal fast path & trainable texture autograd fallback on MPS."""
    dev = torch.device("mps")
    light = gfx.DirectionalShadowLight(
        light_dir=(0.55, 0.80, 0.45),
        ortho_extent=3.0,
        distance=6.0,
        near=0.5,
        far=15.0,
        device=dev,
    )
    shadow_pass = gfx.ShadowMapPass(resolution=192)
    floor = gfx.Mesh.plane(width=5.0, depth=5.0, device=dev)
    cube = gfx.Mesh.cube(size=0.95, device=dev)
    cube_m = gfx.translate((0.0, 0.72, 0.0), device=dev) @ gfx.rotate_axis_angle((0.3, 1.0, 0.2), 0.65, device=dev)
    cam = gfx.Camera.create(eye=(2.1, 1.95, 3.1), target=(0.0, 0.2, 0.0), aspect=133 / 99.0, device=dev)
    tex = gfx.Texture2D.checkerboard(64, 64, device=dev)
    pipe = gfx.RasterPipeline(shader=gfx.ShadowedBlinnPhongShader(pcf_radius=pcf_radius))

    with metal_enabled(False):
        smap_r = shadow_pass(light, mesh_casters=[(cube, cube_m), (floor, None)])
        fb_r = gfx.Framebuffer.create(133, 99, device=dev)
        fb_r = pipe(fb_r, mesh=floor, mvp=cam.mvp(), albedo_tex=tex, camera_pos=cam.eye, shadow_map=smap_r)
        fb_r = pipe(fb_r, mesh=cube, mvp=cam.mvp(cube_m), model=cube_m, albedo_tex=tex, camera_pos=cam.eye, shadow_map=smap_r)

    with metal_enabled(True):
        smap_m = shadow_pass(light, mesh_casters=[(cube, cube_m), (floor, None)])
        fb_m = gfx.Framebuffer.create(133, 99, device=dev)
        fb_m = pipe(fb_m, mesh=floor, mvp=cam.mvp(), albedo_tex=tex, camera_pos=cam.eye, shadow_map=smap_m)
        fb_m = pipe(fb_m, mesh=cube, mvp=cam.mvp(cube_m), model=cube_m, albedo_tex=tex, camera_pos=cam.eye, shadow_map=smap_m)

    assert torch.allclose(smap_m.depth, smap_r.depth, atol=1e-5)
    assert fb_m.vis_tri_id is not None and fb_r.vis_tri_id is not None
    assert torch.equal(fb_m.vis_tri_id, fb_r.vis_tri_id)
    assert torch.allclose(fb_m.depth, fb_r.depth, atol=1e-5)
    assert torch.allclose(fb_m.color, fb_r.color, atol=1e-4)

    if pcf_radius == 1:
        tex_train = gfx.Texture2D.checkerboard(32, 32, trainable=True, device=dev)
        with metal_enabled(True):
            fb_g = pipe(
                gfx.Framebuffer.create(64, 64, device=dev),
                mesh=floor,
                mvp=cam.mvp(),
                albedo_tex=tex_train,
                camera_pos=cam.eye,
                shadow_map=smap_m,
            )
            fb_g.color[..., :3].mean().backward()
        assert tex_train.data.grad is not None
        assert float(tex_train.data.grad.abs().sum().item()) > 0.0


@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS Metal backend unavailable")
def test_metal_hybrid_metaball_ray_and_post_parity() -> None:
    """Verify HybridMetaballRayShader.render_metal and fused Metal PostPipeline match pure-PyTorch on MPS."""
    mod = _load_hybrid_scene_module()
    dev = torch.device("mps")
    graph = mod.HybridSceneGraph(device=dev)
    w, h = 200, 130

    for mode_name in ("ray_only", "hybrid", "depth"):
        with metal_enabled(False):
            fb_ref = graph.render_frame(w, h, anim_t=0.8, mode=mode_name)
        with metal_enabled(True):
            fb_mtl = graph.render_frame(w, h, anim_t=0.8, mode=mode_name)

        assert torch.allclose(fb_mtl.depth, fb_ref.depth, atol=1e-4)
        col_diff = (fb_mtl.color - fb_ref.color).abs()
        assert float(col_diff.mean().item()) < 1e-5
        assert float(torch.quantile(col_diff.reshape(-1), 0.999).item()) < 1e-4

    # Direct PostPipeline parity + autograd preservation check
    raw_fb = gfx.Framebuffer.create(96, 64, clear_color=(0.12, 0.18, 0.28, 1.0), device=dev)
    hdr_c = raw_fb.color.clone()
    hdr_c[20:40, 36:60, :3] = torch.tensor([2.4, 1.3, 0.7], device=dev)
    hdr_fb = gfx.Framebuffer(color=hdr_c, depth=raw_fb.depth)
    post = graph.passes["post"]

    with metal_enabled(False):
        post_ref = post(hdr_fb)
    with metal_enabled(True):
        post_mtl = post(hdr_fb)
    assert torch.allclose(post_mtl.color, post_ref.color, atol=1e-4)

    hdr_grad = hdr_c.detach().clone().requires_grad_(True)
    with metal_enabled(True):
        out_g = post(gfx.Framebuffer(color=hdr_grad, depth=raw_fb.depth))
        out_g.color[..., :3].mean().backward()
    assert hdr_grad.grad is not None and float(hdr_grad.grad.abs().sum().item()) > 0.0


def test_near_plane_clipping_200x200_ground_plane_hard_and_soft() -> None:
    """Standing on a 200x200 ground plane must clip against z_clip >= 0 and render ~0.5 screen coverage."""
    w, h = 96, 64
    floor_cpu = gfx.Mesh.plane(width=200.0, depth=200.0, uv_scale=20.0, device="cpu")
    cam_cpu = gfx.Camera.create(
        eye=(0.0, 0.5, 0.0),
        target=(0.0, 0.5, -5.0),
        fov_deg=60.0,
        aspect=w / float(h),
        near=0.1,
        far=150.0,
        device="cpu",
    )
    shader = gfx.UnlitShader()

    # 1. CPU hard & soft near-plane clipping (verifying zero negative-Z sky leak in soft mode)
    pipe_hard = gfx.RasterPipeline(shader=shader, cull="back", mode="hard")
    fb_cpu_hard = pipe_hard(
        gfx.Framebuffer.create(w, h, clear_color=(0.0, 0.0, 0.0, 0.0), device="cpu"),
        mesh=floor_cpu,
        mvp=cam_cpu.mvp(),
        base_color=(0.2, 0.8, 0.4),
    )
    cov_cpu = float((fb_cpu_hard.depth < 0.9999).to(torch.float32).mean().item())
    assert 0.42 < cov_cpu < 0.55, f"Expected ~0.5 ground coverage after near-plane clip, got {cov_cpu:.3f}"
    assert fb_cpu_hard.vis_tri_id is not None
    valid_ids = fb_cpu_hard.vis_tri_id[fb_cpu_hard.vis_tri_id >= 0]
    assert bool(((valid_ids == 0) | (valid_ids == 1)).all().item())

    pipe_soft = gfx.RasterPipeline(shader=shader, cull="back", mode="soft", soft_sigma_px=0.8)
    fb_cpu_soft = pipe_soft(
        gfx.Framebuffer.create(w, h, clear_color=(0.0, 0.0, 0.0, 0.0), device="cpu"),
        mesh=floor_cpu,
        mvp=cam_cpu.mvp(),
        base_color=(0.2, 0.8, 0.4),
    )
    assert float(fb_cpu_soft.color[2, :, 1].max().item()) < 1e-3, "Negative-Z vertices must not leak onto upper sky!"
    assert float(fb_cpu_soft.color[h - 4, :, 1].mean().item()) > 0.5

    # 2. MPS Metal vs PyTorch parity on near-plane clipped 200x200 floor
    if MPS_AVAILABLE:
        dev = torch.device("mps")
        floor_mps = floor_cpu.to(dev)
        cam_mps = gfx.Camera.create(
            eye=(0.0, 0.5, 0.0),
            target=(0.0, 0.5, -5.0),
            fov_deg=60.0,
            aspect=w / float(h),
            near=0.1,
            far=150.0,
            device=dev,
        )
        tex = gfx.Texture2D.uv_grid(64, 64, cells=8, device=dev)
        with metal_enabled(False):
            fb_ref = pipe_hard(
                gfx.Framebuffer.create(w, h, clear_color=(0.02, 0.03, 0.05, 1.0), device=dev),
                mesh=floor_mps,
                mvp=cam_mps.mvp(),
                albedo_tex=tex,
            )
        with metal_enabled(True):
            fb_mtl = pipe_hard(
                gfx.Framebuffer.create(w, h, clear_color=(0.02, 0.03, 0.05, 1.0), device=dev),
                mesh=floor_mps,
                mvp=cam_mps.mvp(),
                albedo_tex=tex,
            )
        assert fb_mtl.vis_tri_id is not None and fb_ref.vis_tri_id is not None
        assert torch.equal(fb_mtl.vis_tri_id, fb_ref.vis_tri_id)
        assert torch.allclose(fb_mtl.depth, fb_ref.depth, atol=1e-4)
        col_diff = (fb_mtl.color - fb_ref.color).abs()
        # Median / 95th-percentile interior parity < 1e-4 (MPS F.grid_sample sub-texel quantization on 1px uv_grid lines)
        assert float(torch.quantile(col_diff.reshape(-1), 0.95).item()) < 1e-4
        assert float(col_diff.mean().item()) < 2e-3


@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS Metal backend unavailable")
def test_multidraw_vis_tri_preservation_bary_clone_and_cache_clear() -> None:
    """Non-overlapping multi-draw calls must preserve earlier vis_tri_id, and metal_rasterize_vis must not alias bary."""
    dev = torch.device("mps")
    w, h = 96, 64
    cam = gfx.Camera.create(eye=(0.0, 0.0, 4.2), target=(0.0, 0.0, 0.0), aspect=w / float(h), device=dev)
    cube = gfx.Mesh.cube(size=0.8, device=dev)
    left_m = gfx.translate((-1.15, 0.0, 0.0), device=dev)
    right_m = gfx.translate((1.15, 0.0, 0.0), device=dev)
    pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), mode="hard")

    with metal_enabled(False):
        fb_ref = gfx.Framebuffer.create(w, h, device=dev)
        fb_ref = pipe(fb_ref, mesh=cube, mvp=cam.mvp(left_m), base_color=(1.0, 0.2, 0.2))
        left_hits_after_first = int((fb_ref.vis_tri_id[:, : w // 2] >= 0).sum().item())  # type: ignore[index]
        fb_ref = pipe(fb_ref, mesh=cube, mvp=cam.mvp(right_m), base_color=(0.2, 0.6, 1.0))

    with metal_enabled(True):
        fb_mtl = gfx.Framebuffer.create(w, h, device=dev)
        fb_mtl = pipe(fb_mtl, mesh=cube, mvp=cam.mvp(left_m), base_color=(1.0, 0.2, 0.2))
        fb_mtl = pipe(fb_mtl, mesh=cube, mvp=cam.mvp(right_m), base_color=(0.2, 0.6, 1.0))

    assert left_hits_after_first > 100
    assert fb_mtl.vis_tri_id is not None and fb_ref.vis_tri_id is not None
    assert int((fb_mtl.vis_tri_id[:, : w // 2] >= 0).sum().item()) == left_hits_after_first
    assert torch.equal(fb_mtl.vis_tri_id, fb_ref.vis_tri_id)

    # Public metal_rasterize_vis must clone bary so consecutive calls do not overwrite earlier outputs
    cp1 = gfx.transform_homogeneous(cube.vertices, cam.mvp(left_m))
    cp2 = gfx.transform_homogeneous(cube.vertices, cam.mvp(right_m))
    init_d = torch.ones((h, w), dtype=torch.float32, device=dev)
    _, bary1, _ = metal_rasterize_vis(cp1, cube.faces, init_d, w, h)
    bary1_snapshot = bary1.clone()
    _, bary2, _ = metal_rasterize_vis(cp2, cube.faces, init_d, w, h)
    assert torch.equal(bary1, bary1_snapshot)
    assert not torch.equal(bary1, bary2)

    clear_metal_caches()
    fb_after_clear = pipe(gfx.Framebuffer.create(w, h, device=dev), mesh=cube, mvp=cam.mvp(left_m), base_color=(0.4, 0.9, 0.5))
    assert int((fb_after_clear.depth < 0.9999).sum().item()) == left_hits_after_first


@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS Metal backend unavailable")
def test_metal_wrap_repeat_mirror_and_srgb_tonemap_parity() -> None:
    """Verify seamless wrap='repeat', wrap='mirror', and exact piecewise sRGB ACESTonemapPass parity on MPS."""
    dev = torch.device("mps")
    # 2x2 texture: left column = 0.0, right column = 1.0 -> seam at u = 0.0 / 1.0 must bilinearly blend to 0.5!
    tex_data = torch.tensor([[[0.0, 1.0], [0.0, 1.0]]], dtype=torch.float32, device=dev).expand(3, 2, 2).contiguous()
    tex = gfx.Texture2D(tex_data)

    quad = gfx.Mesh(
        vertices=torch.tensor([[-1.0, -1.0, 0.5], [1.0, -1.0, 0.5], [1.0, 1.0, 0.5], [-1.0, 1.0, 0.5]], device=dev),
        faces=torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int64, device=dev),
        normals=torch.tensor([[0.0, 0.0, 1.0]] * 4, device=dev),
        uvs=torch.tensor([[0.999, 0.5], [1.001, 0.5], [1.001, 0.5], [0.999, 0.5]], device=dev),
    )
    eye4 = torch.eye(4, dtype=torch.float32, device=dev)

    pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), cull="none", mode="hard")
    for wrap_mode in ("repeat", "mirror", "clamp"):
        with metal_enabled(False):
            fb_ref = pipe(
                gfx.Framebuffer.create(32, 32, device=dev), mesh=quad, mvp=eye4, albedo_tex=tex, tex_wrap=wrap_mode
            )
        with metal_enabled(True):
            fb_mtl = pipe(
                gfx.Framebuffer.create(32, 32, device=dev), mesh=quad, mvp=eye4, albedo_tex=tex, tex_wrap=wrap_mode
            )
        assert torch.allclose(fb_mtl.color, fb_ref.color, atol=1e-4)
        if wrap_mode == "repeat":
            center_val = float(fb_mtl.color[16, 16, 0].item())
            assert 0.48 < center_val < 0.52, f"Expected seamless ~0.5 wrap blend at u=1.0 seam, got {center_val:.4f}"

    # Piecewise IEC 61966-2-1 sRGB ACESTonemapPass parity (including linear toe < 0.0031308)
    ramp = torch.linspace(0.0, 2.5, 64 * 48 * 3, dtype=torch.float32, device=dev).reshape(48, 64, 3)
    hdr_fb = gfx.Framebuffer(
        color=torch.cat([ramp, torch.ones((48, 64, 1), device=dev)], dim=-1),
        depth=torch.full((48, 64), 0.5, device=dev),
    )
    post_srgb = gfx.PostPipeline([gfx.ACESTonemapPass(exposure=1.0, srgb=True), gfx.VignettePass(strength=0.15)])
    with metal_enabled(False):
        srgb_ref = post_srgb(hdr_fb)
    with metal_enabled(True):
        srgb_mtl = post_srgb(hdr_fb)
    assert torch.allclose(srgb_mtl.color, srgb_ref.color, atol=1e-4)


def test_raster_render_batch_and_hard_silhouette_antialias_pose_grad() -> None:
    """Verify RasterPipeline.render_batch shapes/gradients and mode='hard', antialias=True 3D translation gradients."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    w, h = 64, 64
    cube = gfx.Mesh.cube(size=1.0, device=dev)
    cam_a = gfx.Camera.create(eye=(0.0, 0.5, 3.2), target=(0.0, 0.0, 0.0), aspect=1.0, device=dev)
    cam_b = gfx.Camera.create(eye=(1.4, 0.8, 3.0), target=(0.0, 0.0, 0.0), aspect=1.0, device=dev)

    pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), mode="hard")
    base_col = torch.tensor([0.8, 0.35, 0.2], dtype=torch.float32, device=dev, requires_grad=True)
    colors, depths = pipe.render_batch(
        cube, torch.stack([cam_a.mvp(), cam_b.mvp()], dim=0), width=w, height=h, base_color=base_col
    )
    assert colors.shape == (2, h, w, 4)
    assert depths.shape == (2, h, w)
    assert not torch.allclose(colors[0], colors[1])
    colors.mean().backward()
    assert base_col.grad is not None and float(base_col.grad.abs().sum().item()) > 0.0

    # Analytic silhouette edge antialiasing: recover 3D pose translation gradient on a constant-color mesh in hard mode!
    aa_pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), mode="hard", antialias=True)
    with torch.no_grad():
        target_fb = aa_pipe(
            gfx.Framebuffer.create(w, h, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev),
            mesh=cube,
            mvp=cam_a.mvp(),
            base_color=(1.0, 1.0, 1.0),
        )
        target_rgb = target_fb.color[..., :3].detach()

    offset = torch.tensor([0.32, -0.24, 0.0], dtype=torch.float32, device=dev, requires_grad=True)
    pred_fb = aa_pipe(
        gfx.Framebuffer.create(w, h, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev),
        mesh=cube,
        mvp=cam_a.mvp(gfx.translate(offset)),
        base_color=(1.0, 1.0, 1.0),
    )
    loss = torch.nn.functional.mse_loss(pred_fb.color[..., :3], target_rgb)
    loss.backward()

    assert offset.grad is not None
    assert torch.isfinite(offset.grad).all()
    assert float(offset.grad[0].item()) > 1e-4, f"Expected positive restoring dL/dx for +x shift, got {offset.grad.tolist()}"
    assert float(offset.grad[1].item()) < -1e-4, f"Expected negative restoring dL/dy for -y shift, got {offset.grad.tolist()}"



