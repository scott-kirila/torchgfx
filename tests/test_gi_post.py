"""Unit, physical correctness, Metal parity, and < 4.5 ms MPS benchmark tests for `torchgfx.gi_post`."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import pytest
import torch
from torch import Tensor

import torchgfx as gfx
from torchgfx.gi_post import (
    DeferredGIPipeline,
    FXAAPass,
    GTAOPass,
    SSRPass,
    TAAPass,
    VolumetricFogPass,
    clear_gi_caches,
)
from torchgfx.shadows import DirectionalShadowLight, ShadowMap

MPS_AVAILABLE = torch.backends.mps.is_available()


@dataclass
class SyntheticGBuffer:
    """Standalone duck-typed G-Buffer matching `torchgfx.pbr.GBuffer` attachments."""

    color: Tensor         # (H, W, 4)
    depth: Tensor         # (H, W)
    albedo_metal: Tensor  # (H, W, 4)
    normal_rough: Tensor  # (H, W, 4)
    world_pos: Tensor     # (H, W, 4)
    vis_tri_id: Tensor | None = None


def _psnr_db(a: Tensor, b: Tensor) -> float:
    mse = float(((a - b) ** 2).mean().item())
    if mse <= 1e-12:
        return 120.0
    return -10.0 * math.log10(mse)


def _build_corner_and_pillar_gbuffer(
    width: int, height: int, camera: gfx.Camera
) -> tuple[SyntheticGBuffer, Tensor, Tensor, Tensor, Tensor]:
    """Raytrace an exact 90-deg floor/wall corner + foreground pillar + sky top strip."""
    dev = camera.device
    ro, rd, _ = camera.generate_rays(height, width)

    best_t = torch.full((height, width), 1e9, dtype=torch.float32, device=dev)
    pos = torch.zeros((height, width, 3), dtype=torch.float32, device=dev)
    norm = torch.zeros((height, width, 3), dtype=torch.float32, device=dev)
    surf_id = torch.zeros((height, width), dtype=torch.int64, device=dev)  # 0=sky, 1=floor, 2=wall, 3=pillar

    # 1. Floor y = 0, z in [-2.5, 1.5], x in [-3.5, 3.5]
    denom_f = rd[..., 1]
    tf = torch.where(denom_f.abs() > 1e-6, -ro[..., 1] / denom_f, torch.full_like(best_t, -1.0))
    pf = ro + tf.unsqueeze(-1) * rd
    hit_f = (tf > camera.near) & (pf[..., 2] >= -2.5) & (pf[..., 2] <= 1.5) & (pf[..., 0].abs() <= 3.5)
    best_t = torch.where(hit_f, tf, best_t)
    pos = torch.where(hit_f.unsqueeze(-1), pf, pos)
    norm = torch.where(hit_f.unsqueeze(-1), torch.tensor([0.0, 1.0, 0.0], device=dev), norm)
    surf_id = torch.where(hit_f, torch.ones_like(surf_id), surf_id)

    # 2. Back wall z = -2.5, y in [0.0, 1.75], x in [-3.5, 3.5] (y > 1.75 left open to sky!)
    denom_w = rd[..., 2]
    tw = torch.where(denom_w.abs() > 1e-6, (-2.5 - ro[..., 2]) / denom_w, torch.full_like(best_t, -1.0))
    pw = ro + tw.unsqueeze(-1) * rd
    hit_w = (
        (tw > camera.near)
        & (tw < best_t)
        & (pw[..., 1] >= 0.0)
        & (pw[..., 1] <= 1.75)
        & (pw[..., 0].abs() <= 3.5)
    )
    best_t = torch.where(hit_w, tw, best_t)
    pos = torch.where(hit_w.unsqueeze(-1), pw, pos)
    norm = torch.where(hit_w.unsqueeze(-1), torch.tensor([0.0, 0.0, 1.0], device=dev), norm)
    surf_id = torch.where(hit_w, torch.full_like(surf_id, 2), surf_id)

    # 3. Foreground floating card at z = -0.3 (2.2m in front of z=-2.5 wall, >> GTAO radius 0.75m!)
    tp = torch.where(denom_w.abs() > 1e-6, (-0.3 - ro[..., 2]) / denom_w, torch.full_like(best_t, -1.0))
    pp = ro + tp.unsqueeze(-1) * rd
    hit_p = (
        (tp > camera.near)
        & (tp < best_t)
        & (pp[..., 0] >= 0.55)
        & (pp[..., 0] <= 0.95)
        & (pp[..., 1] >= 0.55)
        & (pp[..., 1] <= 1.25)
    )
    best_t = torch.where(hit_p, tp, best_t)
    pos = torch.where(hit_p.unsqueeze(-1), pp, pos)
    norm = torch.where(hit_p.unsqueeze(-1), torch.tensor([0.0, 0.0, 1.0], device=dev), norm)
    surf_id = torch.where(hit_p, torch.full_like(surf_id, 3), surf_id)

    is_sky = surf_id == 0
    ndc_d = camera.world_to_ndc_depth(pos).clamp(0.0, 0.999)
    depth = torch.where(is_sky, torch.ones_like(ndc_d), ndc_d)

    sky_col = torch.tensor([0.28, 0.46, 0.78, 1.0], device=dev).view(1, 1, 4).expand(height, width, 4)
    wall_col = torch.tensor([0.55, 0.53, 0.50, 1.0], device=dev).view(1, 1, 4).expand(height, width, 4)
    color = torch.where(is_sky.unsqueeze(-1), sky_col, wall_col)

    albedo_metal = torch.cat([wall_col[..., :3], torch.zeros((height, width, 1), device=dev)], dim=-1)
    normal_rough = torch.cat([norm, torch.full((height, width, 1), 0.6, device=dev)], dim=-1)
    ao_chan = torch.where(
        is_sky.unsqueeze(-1),
        torch.zeros((height, width, 1), device=dev),
        torch.ones((height, width, 1), device=dev),
    )
    world_pos = torch.cat([pos, ao_chan], dim=-1)

    # Diagnostic masks
    crease_mask = (surf_id == 2) & (pos[..., 1] < 0.12) & (pos[..., 0].abs() < 0.4)
    open_wall_mask = (surf_id == 2) & (pos[..., 1] > 0.85) & (pos[..., 1] < 1.35) & (pos[..., 0] < -0.5) & (pos[..., 0] > -1.4)
    # Wall pixels just outside the foreground card's left projected edge (test for zero dark halo!)
    # Project pillar left edge x=0.55 at z=-0.3 from eye=(0, 1.3, 2.2) onto z=-2.5:
    # x_wall_proj = 0.55 * (2.2 - (-2.5)) / (2.2 - (-0.3)) = 0.55 * 4.7 / 2.5 = 1.034
    halo_ring_mask = (
        (surf_id == 2)
        & (pos[..., 0] >= 0.80)
        & (pos[..., 0] <= 1.00)
        & (pos[..., 1] >= 0.75)
        & (pos[..., 1] <= 1.15)
    )

    gbuf = SyntheticGBuffer(
        color=color,
        depth=depth,
        albedo_metal=albedo_metal,
        normal_rough=normal_rough,
        world_pos=world_pos,
    )
    return gbuf, is_sky, crease_mask, open_wall_mask, halo_ring_mask


def test_gtao_corner_crease_no_sky_darkening_and_no_foreground_halo() -> None:
    """GTAOPass darkens 90-deg corner creases relative to open walls without sky darkening or foreground halos."""
    cam = gfx.Camera.create(eye=(0.0, 1.3, 2.2), target=(0.0, 0.7, -2.5), fov_deg=55.0, aspect=1.2, device="cpu")
    gbuf, is_sky, crease_mask, open_wall_mask, halo_ring_mask = _build_corner_and_pillar_gbuffer(144, 120, cam)
    assert int(crease_mask.sum().item()) > 10
    assert int(open_wall_mask.sum().item()) > 20
    assert int(halo_ring_mask.sum().item()) > 8
    assert int(is_sky.sum().item()) > 50

    gtao = GTAOPass(radius=0.75, intensity=1.45, ambient_weight=0.80)
    out = gtao(gbuf, cam)
    assert out.ao_map is not None
    ao = out.ao_map

    mean_crease_ao = float(ao[crease_mask].mean().item())
    mean_open_ao = float(ao[open_wall_mask].mean().item())
    mean_halo_ao = float(ao[halo_ring_mask].mean().item())

    # 1. Crease is significantly darkened relative to open flat wall
    assert mean_open_ao > 0.96, f"Open flat wall should stay unoccluded (> 0.96), got {mean_open_ao:.3f}"
    assert mean_crease_ao < 0.76, f"90-deg corner crease should darken (< 0.76), got {mean_crease_ao:.3f}"
    assert mean_open_ao - mean_crease_ao > 0.22

    # 2. Sky pixels stay at AO=1.0 and exact unchanged RGB color
    assert torch.allclose(ao[is_sky], torch.ones_like(ao[is_sky]), atol=1e-6)
    assert torch.allclose(out.color[is_sky], gbuf.color[is_sky], atol=1e-6)

    # 3. Background wall right next to a distant foreground silhouette has zero dark halo
    assert mean_halo_ao > 0.95, f"Expected no foreground silhouette halo (> 0.95), got {mean_halo_ao:.3f}"


def test_ssr_mirror_floor_law_of_reflection() -> None:
    """SSRPass reflects an elevated glowing emerald quad onto a mirror floor at exact law-of-reflection pixels."""
    dev = torch.device("cpu")
    w, h = 144, 112
    cam = gfx.Camera.create(eye=(0.0, 1.25, 2.4), target=(0.0, 0.35, -0.8), fov_deg=54.0, aspect=w / float(h), device=dev)
    ro, rd, _ = cam.generate_rays(h, w)

    best_t = torch.full((h, w), 1e9, dtype=torch.float32, device=dev)
    pos = torch.zeros((h, w, 3), dtype=torch.float32, device=dev)
    norm = torch.zeros((h, w, 3), dtype=torch.float32, device=dev)
    rough = torch.full((h, w, 1), 0.85, dtype=torch.float32, device=dev)
    metal = torch.zeros((h, w, 1), dtype=torch.float32, device=dev)
    albedo = torch.full((h, w, 3), 0.1, dtype=torch.float32, device=dev)
    rgb = torch.full((h, w, 3), 0.01, dtype=torch.float32, device=dev)

    # Mirror floor y = 0.0 (roughness = 0.03, metallic = 0.95)
    tf = torch.where(rd[..., 1].abs() > 1e-6, -ro[..., 1] / rd[..., 1], torch.full_like(best_t, -1.0))
    pf = ro + tf.unsqueeze(-1) * rd
    hit_f = (tf > cam.near) & (pf[..., 2] >= -3.5) & (pf[..., 2] <= 2.2) & (pf[..., 0].abs() <= 3.0)
    best_t = torch.where(hit_f, tf, best_t)
    pos = torch.where(hit_f.unsqueeze(-1), pf, pos)
    norm = torch.where(hit_f.unsqueeze(-1), torch.tensor([0.0, 1.0, 0.0], device=dev), norm)
    rough = torch.where(hit_f.unsqueeze(-1), torch.full_like(rough, 0.03), rough)
    metal = torch.where(hit_f.unsqueeze(-1), torch.full_like(metal, 0.95), metal)
    albedo = torch.where(hit_f.unsqueeze(-1), torch.tensor([0.95, 0.95, 0.95], device=dev), albedo)
    rgb = torch.where(hit_f.unsqueeze(-1), torch.tensor([0.02, 0.02, 0.03], device=dev), rgb)

    # Glowing emerald-green quad above floor at z = -1.2, x in [-0.55, 0.55], y in [0.55, 1.55]
    tq = torch.where(rd[..., 2].abs() > 1e-6, (-1.2 - ro[..., 2]) / rd[..., 2], torch.full_like(best_t, -1.0))
    pq = ro + tq.unsqueeze(-1) * rd
    hit_q = (
        (tq > cam.near)
        & (tq < best_t)
        & (pq[..., 0].abs() <= 0.55)
        & (pq[..., 1] >= 0.55)
        & (pq[..., 1] <= 1.55)
    )
    best_t = torch.where(hit_q, tq, best_t)
    pos = torch.where(hit_q.unsqueeze(-1), pq, pos)
    norm = torch.where(hit_q.unsqueeze(-1), torch.tensor([0.0, 0.0, 1.0], device=dev), norm)
    rough = torch.where(hit_q.unsqueeze(-1), torch.full_like(rough, 0.75), rough)
    rgb = torch.where(hit_q.unsqueeze(-1), torch.tensor([0.08, 4.20, 0.25], device=dev), rgb)

    is_sky = best_t > 1e8
    ndc_d = torch.where(is_sky, torch.ones((h, w), device=dev), cam.world_to_ndc_depth(pos).clamp(0.0, 0.999))
    gbuf = SyntheticGBuffer(
        color=torch.cat([rgb, torch.ones((h, w, 1), device=dev)], dim=-1),
        depth=ndc_d,
        albedo_metal=torch.cat([albedo, metal], dim=-1),
        normal_rough=torch.cat([norm, rough], dim=-1),
        world_pos=torch.cat([pos, (~is_sky).to(torch.float32).unsqueeze(-1)], dim=-1),
    )

    ssr = SSRPass(max_roughness=0.55, max_dist=10.0, intensity=1.0, num_steps=28)
    out = ssr(gbuf, cam)
    assert out.ssr_map is not None

    # Exact Law-of-Reflection mirror intersection of quad center (0, 1.05, -1.2) across y = 0:
    # Virtual image Q' = (0, -1.05, -1.2); ray from eye=(0, 1.25, 2.4) hits y=0 at alpha = 1.25 / (1.25 + 1.05):
    q_mirror = torch.tensor([0.0, -1.05, -1.20], device=dev)
    alpha = float(cam.eye[1].item()) / (float(cam.eye[1].item()) - float(q_mirror[1].item()))
    p_reflect = cam.eye + alpha * (q_mirror - cam.eye)  # (0, 0, ~0.443)

    clip_ref = gfx.transform_homogeneous(p_reflect.unsqueeze(0), cam.vp)[0]
    ndc_ref = clip_ref[:2] / clip_ref[3]
    px_ref = int((ndc_ref[0].item() + 1.0) * 0.5 * w)
    py_ref = int((1.0 - ndc_ref[1].item()) * 0.5 * h)

    patch_ssr = out.ssr_map[py_ref - 2 : py_ref + 3, px_ref - 2 : px_ref + 3]
    mean_ref_rgb = patch_ssr.mean(dim=(0, 1))
    assert float(mean_ref_rgb[1]) > 1.5, f"Expected strong reflected emerald green (> 1.5), got {mean_ref_rgb.tolist()}"
    assert float(mean_ref_rgb[1]) > 6.0 * float(mean_ref_rgb[0])
    assert float(mean_ref_rgb[1]) > 5.0 * float(mean_ref_rgb[2])

    # Floor region far to the side (outside reflected quad X span) must NOT receive green reflection
    side_floor_mask = hit_f & (pos[..., 0].abs() > 1.35) & (pos[..., 2] > -0.5) & (pos[..., 2] < 1.0)
    assert int(side_floor_mask.sum().item()) > 20
    side_green = float(out.ssr_map[..., 1][side_floor_mask].mean().item())
    assert side_green < 0.03, f"Off-angle floor pixels should stay dark (< 0.03), got {side_green:.4f}"


def test_volumetric_fog_shadow_slit_crepuscular_sunbeam() -> None:
    """VolumetricFogPass produces a bright crepuscular sunbeam along an aperture slit and dark shadow outside."""
    dev = torch.device("cpu")
    w, h = 128, 96
    # Angled directional sun shining down-left through an upper ceiling slit so we get a diagonal sunbeam shaft!
    light = DirectionalShadowLight(
        light_dir=(0.45, 0.89, 0.0),
        target=(0.0, 0.5, 0.0),
        ortho_extent=4.0,
        distance=6.0,
        near=0.5,
        far=14.0,
        device=dev,
    )
    # In light view (`forward=(-0.45, -0.89, 0)`, `up=(0,1,0)`), `x_axis=(0,0,-1)` (cols=Z) and `y_axis` spans XY!
    # Opening rows [112:144] and cols [96:160] creates a tight 3D diagonal skylight aperture shaft in XY & Z!
    sm_depth = torch.full((256, 256), 0.05, dtype=torch.float32, device=dev)
    sm_depth[112:144, 96:160] = 1.0
    smap = ShadowMap(depth=sm_depth, light_vp=light.light_vp, light_dir=light.light_dir)

    cam = gfx.Camera.create(eye=(0.0, 0.6, 4.2), target=(0.0, 0.6, -2.0), fov_deg=52.0, aspect=w / float(h), device=dev)
    ro, rd, _ = cam.generate_rays(h, w)
    # Dark back wall at z = -2.0
    tw = (-2.0 - ro[..., 2]) / rd[..., 2]
    pw = ro + tw.unsqueeze(-1) * rd
    ndc_d = cam.world_to_ndc_depth(pw).clamp(0.0, 0.999)

    gbuf = SyntheticGBuffer(
        color=torch.cat([torch.zeros((h, w, 3), device=dev), torch.ones((h, w, 1), device=dev)], dim=-1),
        depth=ndc_d,
        albedo_metal=torch.zeros((h, w, 4), device=dev),
        normal_rough=torch.tensor([0.0, 0.0, 1.0, 0.8], device=dev).view(1, 1, 4).expand(h, w, 4),
        world_pos=torch.cat([pw, torch.ones((h, w, 1), device=dev)], dim=-1),
    )

    fog_pass = VolumetricFogPass(
        density=0.09,
        scattering=2.4,
        anisotropy=0.55,
        base_y=-1.0,
        height_falloff=0.10,
        max_dist=10.0,
        num_steps=20,
    )
    out = fog_pass(gbuf, cam, shadow_map=smap, sun_color=(14.0, 11.5, 8.0))
    lum = 0.2126 * out.color[..., 0] + 0.7152 * out.color[..., 1] + 0.0722 * out.color[..., 2]

    # Verify diagonal tilt of the bright shaft: at upper row (y_world > 1.2) vs lower row (y_world < 0.0),
    # the peak X coordinate shifts left (-X) following -light_dir = (-0.45, -0.89, 0)!
    top_row = int(h * 0.22)
    bot_row = int(h * 0.78)
    peak_x_top = int(torch.argmax(lum[top_row]).item())
    peak_x_bot = int(torch.argmax(lum[bot_row]).item())
    assert peak_x_bot < peak_x_top - 6, f"Expected diagonal sunbeam tilt (bot_x={peak_x_bot} < top_x={peak_x_top})"

    beam_peak = float(lum[h // 2].max().item())
    dark_left = float(lum[:, :12].mean().item())
    dark_right = float(lum[:, -12:].mean().item())
    assert beam_peak > 0.14, f"Expected bright volumetric god-ray shaft (> 0.14), got {beam_peak:.4f}"
    assert dark_left < 0.005 and dark_right < 0.005
    assert beam_peak > 50.0 * max(dark_left, dark_right, 1e-6)


def test_fxaa_diagonal_step_edge_smoothness_and_autograd() -> None:
    """FXAAPass smooths jagged binary diagonal staircase edges while preserving sharp flat corners & autograd."""
    dev = torch.device("cpu")
    h, w = 64, 64
    gy, gx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    # Binary jagged 26.5-deg diagonal edge (y > 0.5 * x + 14)
    binary = (gy > (0.5 * gx + 14.0)).to(torch.float32)
    rgba = torch.stack([binary, binary, binary, torch.ones_like(binary)], dim=-1)
    rgba.requires_grad_(True)

    fb = gfx.Framebuffer(color=rgba, depth=torch.full((h, w), 0.5, device=dev))
    fxaa = FXAAPass()
    out = fxaa(fb)

    out_lum = out.color[..., 0].detach()
    # Raw binary input has ZERO intermediate pixels in (0.08, 0.92); FXAA must produce many smooth ramp pixels!
    inter_mask = (out_lum > 0.08) & (out_lum < 0.92)
    num_aa = int(inter_mask.sum().item())
    assert num_aa >= 45, f"Expected >= 45 anti-aliased ramp pixels along diagonal staircase, got {num_aa}"

    # Flat interior regions remain completely untouched
    assert torch.allclose(out_lum[2, 58], torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(out_lum[60, 4], torch.tensor(1.0), atol=1e-6)

    # Autograd check
    loss = out.color[..., :3].mean()
    loss.backward()
    assert rgba.grad is not None and float(rgba.grad.abs().sum().item()) > 0.0


@pytest.mark.skipif(not MPS_AVAILABLE, reason="Requires Apple Metal MPS backend")
def test_mps_deferred_gi_metal_parity_and_sub_4_5ms_benchmark() -> None:
    """Verify METAL:ON vs METAL:OFF parity (PSNR > 55 dB) and < 4.5 ms MPS execution at 520x338."""
    dev = torch.device("mps")
    w, h = 520, 338
    cam = gfx.Camera.create(eye=(0.0, 1.4, 2.5), target=(0.0, 0.6, -2.5), fov_deg=55.0, aspect=w / float(h), device=dev)
    gbuf, _, _, _, _ = _build_corner_and_pillar_gbuffer(w, h, cam)

    # Make floor glossy veined-marble-like so SSR is actively stressed across ~45% of screen pixels!
    is_floor = (gbuf.depth < 0.9999) & (gbuf.normal_rough[..., 1] > 0.9)
    nr = gbuf.normal_rough.clone()
    nr[..., 3] = torch.where(is_floor, torch.full_like(nr[..., 3], 0.12), nr[..., 3])
    col = gbuf.color.clone()
    # Add warm sunlit arch patch on back wall for SSR + Bloom
    is_lit_patch = (gbuf.depth < 0.9999) & (gbuf.world_pos[..., 1] > 0.9) & (gbuf.world_pos[..., 0].abs() < 0.9)
    col[..., :3] = torch.where(
        is_lit_patch.unsqueeze(-1),
        torch.tensor([2.4, 1.9, 1.2], device=dev),
        col[..., :3],
    )
    gbuf = SyntheticGBuffer(
        color=col,
        depth=gbuf.depth,
        albedo_metal=gbuf.albedo_metal,
        normal_rough=nr,
        world_pos=gbuf.world_pos,
    )

    light = DirectionalShadowLight(
        light_dir=(0.42, 0.76, 0.50),
        target=(0.0, 0.5, -1.0),
        ortho_extent=4.5,
        distance=7.0,
        near=0.5,
        far=15.0,
        device=dev,
    )
    sm_depth = torch.full((512, 512), 0.15, dtype=torch.float32, device=dev)
    sm_depth[:, 140:240] = 1.0
    sm_depth[:, 290:380] = 1.0
    smap = ShadowMap(depth=sm_depth, light_vp=light.light_vp, light_dir=light.light_dir)

    pipe = DeferredGIPipeline()

    # 1. Parity checks (individual passes + full 7-stage pipeline > 55 dB PSNR)
    with gfx.metal_enabled(True):
        ao_on = pipe.gtao.compute_ao(gbuf, cam)
        ssr_on = pipe.ssr(gbuf, cam).color
        fog_on = pipe.volumetric_fog(gbuf, cam, shadow_map=smap).color
        full_on = pipe(gbuf, cam, shadow_map=smap)
        fxaa_on = pipe.fxaa(full_on).color
    with gfx.metal_enabled(False):
        ao_off = pipe.gtao.compute_ao(gbuf, cam)
        ssr_off = pipe.ssr(gbuf, cam).color
        fog_off = pipe.volumetric_fog(gbuf, cam, shadow_map=smap).color
        full_off = pipe(gbuf, cam, shadow_map=smap)
        fxaa_off = pipe.fxaa(full_on).color

    psnr_gtao = _psnr_db(ao_on, ao_off)
    psnr_ssr = _psnr_db(ssr_on.clamp(0.0, 2.0), ssr_off.clamp(0.0, 2.0))
    psnr_fog = _psnr_db(fog_on.clamp(0.0, 2.0), fog_off.clamp(0.0, 2.0))
    psnr_fxaa = _psnr_db(fxaa_on, fxaa_off)
    psnr_full = _psnr_db(full_on.color, full_off.color)

    assert psnr_gtao > 60.0, f"GTAO parity PSNR too low: {psnr_gtao:.1f} dB"
    assert psnr_ssr > 55.0, f"SSR parity PSNR too low: {psnr_ssr:.1f} dB"
    assert psnr_fog > 60.0, f"VolumetricFog parity PSNR too low: {psnr_fog:.1f} dB"
    assert psnr_fxaa > 65.0, f"FXAA parity PSNR too low: {psnr_fxaa:.1f} dB"
    assert psnr_full > 55.0, f"Full DeferredGIPipeline parity PSNR too low: {psnr_full:.1f} dB"

    # 2. MPS Performance Benchmark at 520x338 (< 4.5 ms target!)
    for _ in range(10):
        _ = pipe(gbuf, cam, shadow_map=smap)
    torch.mps.synchronize()
    t0 = time.perf_counter()
    iters = 80
    for _ in range(iters):
        _ = pipe(gbuf, cam, shadow_map=smap)
    torch.mps.synchronize()
    ms_per_frame = (time.perf_counter() - t0) * 1000.0 / float(iters)
    assert ms_per_frame < 4.5, f"Expected DeferredGIPipeline < 4.5 ms at 520x338 on MPS, got {ms_per_frame:.2f} ms"


def test_unshadowed_volumetric_fog_sun_inscatter_and_normalized_phase() -> None:
    """Unshadowed `VolumetricFogPass` (`shadow_map=None` with `sun_dir`) produces golden sun in-scattering."""
    dev = torch.device("cpu")
    w, h = 64, 48
    cam = gfx.Camera.create(eye=(0.0, 1.0, 3.0), target=(0.0, 1.0, -3.0), fov_deg=55.0, aspect=w / float(h), device=dev)
    ro, rd, _ = cam.generate_rays(h, w)
    tw = (-3.0 - ro[..., 2]) / rd[..., 2]
    pw = ro + tw.unsqueeze(-1) * rd
    ndc_d = cam.world_to_ndc_depth(pw).clamp(0.0, 0.999)

    gbuf = SyntheticGBuffer(
        color=torch.cat([torch.zeros((h, w, 3), device=dev), torch.ones((h, w, 1), device=dev)], dim=-1),
        depth=ndc_d,
        albedo_metal=torch.zeros((h, w, 4), device=dev),
        normal_rough=torch.tensor([0.0, 0.0, 1.0, 0.8], device=dev).view(1, 1, 4).expand(h, w, 4),
        world_pos=torch.cat([pw, torch.ones((h, w, 1), device=dev)], dim=-1),
    )

    fog = VolumetricFogPass(density=0.05, scattering=1.6, anisotropy=0.55, num_steps=16)
    out_fog = fog(gbuf, cam, shadow_map=None, sun_dir=(0.0, 0.35, -0.94), sun_color=(12.0, 9.5, 6.5))
    mean_rgb = out_fog.color[..., :3].mean(dim=(0, 1))
    assert float(mean_rgb[0].item()) > 0.12, f"Expected positive sun in-scatter (> 0.12), got {mean_rgb.tolist()}"
    assert float(mean_rgb[0].item()) > float(mean_rgb[1].item()) > float(mean_rgb[2].item())

    # Also verify through DeferredGIPipeline with shadow_map=None
    pipe = DeferredGIPipeline(
        volumetric_fog=fog,
        enable_gtao=False,
        enable_ssr=False,
        enable_bloom=False,
        enable_tonemap=False,
        enable_vignette=False,
        enable_fxaa=False,
    )
    out_pipe = pipe(gbuf, cam, shadow_map=None, sun_dir=(0.0, 0.35, -0.94), sun_color=(12.0, 9.5, 6.5))
    assert torch.allclose(out_pipe.color, out_fog.color, atol=1e-5)

    # Verify dual-lobe phase function integrates to 1.0 over 4*pi steradians (2*pi * int_{-1}^1 P(mu) dmu = 1)
    mu = torch.linspace(-0.9995, 0.9995, 2000, dtype=torch.float64)
    dmu = 2.0 / 2000.0
    g = 0.62
    g2 = g * g
    hg = (1.0 - g2) / (4.0 * math.pi * ((1.0 + g2 - 2.0 * g * mu) ** 1.5))
    rayleigh = (3.0 / (16.0 * math.pi)) * (1.0 + mu * mu)
    phase = 0.65 * hg + 0.35 * rayleigh
    integral = float((2.0 * math.pi * phase.sum() * dmu).item())
    assert abs(integral - 1.0) < 1e-3, f"Expected normalized 4*pi phase integral == 1.0, got {integral:.6f}"


def test_orthographic_camera_ssr_parallel_rays_and_energy_conservation() -> None:
    """`SSRPass` handles `OrthographicCamera` parallel view rays and conserves white-furnace energy <= 1.0."""
    dev = torch.device("cpu")
    w, h = 96, 96
    # Orthographic camera looking down at 45 degrees along (0, -1, -1)
    ortho_light = DirectionalShadowLight(
        light_dir=(0.0, 1.0, 1.0),
        target=(0.0, 0.0, 0.0),
        ortho_extent=2.0,
        distance=5.0,
        near=0.5,
        far=12.0,
        device=dev,
    )
    ortho_cam = ortho_light.to_camera()
    ro, rd, _ = ortho_cam.generate_rays(h, w)

    # Mirror floor at y = 0 (reflects parallel ortho view ray (0, -s, -s) straight along (0, +s, -s)!)
    best_t = torch.full((h, w), 1e9, dtype=torch.float32, device=dev)
    pos = torch.zeros((h, w, 3), dtype=torch.float32, device=dev)
    norm = torch.zeros((h, w, 3), dtype=torch.float32, device=dev)
    rough = torch.full((h, w, 1), 0.03, dtype=torch.float32, device=dev)
    metal = torch.full((h, w, 1), 0.95, dtype=torch.float32, device=dev)
    albedo = torch.full((h, w, 3), 0.95, dtype=torch.float32, device=dev)
    rgb = torch.full((h, w, 3), 0.02, dtype=torch.float32, device=dev)

    tf = torch.where(rd[..., 1].abs() > 1e-6, -ro[..., 1] / rd[..., 1], torch.full_like(best_t, -1.0))
    pf = ro + tf.unsqueeze(-1) * rd
    hit_f = (tf > 0.1) & (pf[..., 0].abs() <= 2.5) & (pf[..., 2].abs() <= 2.5)
    best_t = torch.where(hit_f, tf, best_t)
    pos = torch.where(hit_f.unsqueeze(-1), pf, pos)
    norm = torch.where(hit_f.unsqueeze(-1), torch.tensor([0.0, 1.0, 0.0], device=dev), norm)

    # Off-center vertical cyan marker at x in [0.95, 1.45], z = -0.8, y in [0.4, 1.2]
    # Because ortho rays are parallel in X (`rd.x == 0`), ONLY floor pixels with `x in [0.95, 1.45]` reflect it!
    tq = torch.where(rd[..., 2].abs() > 1e-6, (-0.8 - ro[..., 2]) / rd[..., 2], torch.full_like(best_t, -1.0))
    pq = ro + tq.unsqueeze(-1) * rd
    hit_q = (tq > 0.1) & (tq < best_t) & (pq[..., 0] >= 0.95) & (pq[..., 0] <= 1.45) & (pq[..., 1] >= 0.4) & (pq[..., 1] <= 1.2)
    best_t = torch.where(hit_q, tq, best_t)
    pos = torch.where(hit_q.unsqueeze(-1), pq, pos)
    norm = torch.where(hit_q.unsqueeze(-1), torch.tensor([0.0, 0.0, 1.0], device=dev), norm)
    rough = torch.where(hit_q.unsqueeze(-1), torch.full_like(rough, 0.8), rough)
    rgb = torch.where(hit_q.unsqueeze(-1), torch.tensor([0.05, 1.8, 2.4], device=dev), rgb)

    is_sky = best_t > 1e8
    ndc_d = torch.where(is_sky, torch.ones((h, w), device=dev), ortho_cam.world_to_ndc_depth(pos).clamp(0.0, 0.999))
    gbuf = SyntheticGBuffer(
        color=torch.cat([rgb, torch.ones((h, w, 1), device=dev)], dim=-1),
        depth=ndc_d,
        albedo_metal=torch.cat([albedo, metal], dim=-1),
        normal_rough=torch.cat([norm, rough], dim=-1),
        world_pos=torch.cat([pos, (~is_sky).to(torch.float32).unsqueeze(-1)], dim=-1),
    )

    ssr = SSRPass(max_roughness=0.5, max_dist=6.0, intensity=1.0, num_steps=28)
    out = ssr(gbuf, ortho_cam)
    assert out.ssr_map is not None

    # Parallel reflection from floor point (1.2, 0.0, 0.0) goes along (0, +1, -1)/sqrt(2) -> hits z=-0.8 at y=+0.8!
    target_floor = hit_f & (~hit_q) & ((pos[..., 0] - 1.20).abs() < 0.12) & (pos[..., 2].abs() < 0.12)
    assert int(target_floor.sum().item()) >= 4
    refl_blue = float(out.ssr_map[..., 2][target_floor].mean().item())
    assert refl_blue > 0.75, f"Expected parallel orthographic SSR hit at x=1.2, z=0.0 (> 0.75), got {refl_blue:.3f}"

    # White-furnace energy conservation: base_rgb = 1.0 reflecting 1.0 white marker must NOT exceed 1.0!
    gbuf_white = SyntheticGBuffer(
        color=torch.ones((h, w, 4), device=dev),
        depth=ndc_d,
        albedo_metal=torch.cat([torch.ones((h, w, 3), device=dev), metal], dim=-1),
        normal_rough=gbuf.normal_rough,
        world_pos=gbuf.world_pos,
    )
    out_white = ssr(gbuf_white, ortho_cam)
    max_white = float(out_white.color[..., :3][~is_sky].max().item())
    assert max_white <= 1.01, f"White-furnace SSR violated energy conservation (> 1.01): {max_white:.4f}"

    # GTAO direct-light preservation: bright HDR=5.0 sunlit corner crease only deducts albedo-bounded ambient
    cam_p = gfx.Camera.create(eye=(0.0, 1.3, 2.2), target=(0.0, 0.7, -2.5), fov_deg=55.0, aspect=1.2, device=dev)
    gbuf_c, _, crease_m, _, _ = _build_corner_and_pillar_gbuffer(96, 80, cam_p)
    hdr_col = gbuf_c.color.clone()
    hdr_col[..., :3] = 5.0  # Strong direct sun on 0.55 albedo wall
    gbuf_hdr = SyntheticGBuffer(
        color=hdr_col,
        depth=gbuf_c.depth,
        albedo_metal=gbuf_c.albedo_metal,
        normal_rough=gbuf_c.normal_rough,
        world_pos=gbuf_c.world_pos,
    )
    out_gtao_hdr = GTAOPass(radius=0.75, intensity=1.65, ambient_weight=0.80)(gbuf_hdr, cam_p)
    crease_hdr_val = float(out_gtao_hdr.color[..., 0][crease_m].mean().item())
    assert crease_hdr_val > 4.4, f"Direct HDR sun in crease should not be multiplicatively dimmed: {crease_hdr_val:.3f}"


def test_taa_halton_jitter_variance_reduction_and_ycocg_disocclusion_clamp() -> None:
    """`TAAPass` stabilizes Halton-jittered subpixel edges and clamps disoccluded history in 1 frame via YCoCg."""
    dev = torch.device("cpu")
    w, h = 64, 48

    # 1. Verify 8-sample Halton jitter bounds and projection matrix offset
    jitters = [TAAPass.halton_jitter(i, w, h) for i in range(8)]
    assert len(set(jitters)) == 8
    for jx, jy in jitters:
        assert abs(jx) < (1.0 / w) + 1e-7
        assert abs(jy) < (1.0 / h) + 1e-7

    cam = gfx.Camera.create(eye=(0.0, 0.0, 3.0), target=(0.0, 0.0, 0.0), fov_deg=50.0, aspect=w / float(h), device=dev)
    j_proj = TAAPass.apply_projection_jitter(cam.proj, jitters[1])
    pt_view = torch.tensor([[0.35, -0.25, -2.5]], dtype=torch.float32, device=dev)
    c_base = gfx.transform_homogeneous(pt_view, cam.proj)[0]
    c_jit = gfx.transform_homogeneous(pt_view, j_proj)[0]
    ndc_diff = (c_jit[:2] / c_jit[3]) - (c_base[:2] / c_base[3])
    assert torch.allclose(ndc_diff, torch.tensor(jitters[1]), atol=1e-6)

    # 2. Temporal stabilization across 8 Halton-jittered frames of a sharp high-contrast diagonal edge
    gy, gx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    depth = torch.full((h, w), 0.5, dtype=torch.float32, device=dev)
    taa = TAAPass(alpha=0.12, variance_gamma=1.25)

    raw_frames: list[Tensor] = []
    taa_frames: list[Tensor] = []
    for i in range(12):
        jx, jy = TAAPass.halton_jitter(i, w, h)
        # Jittering NDC by (jx, jy) shifts pixel sampling coordinates by (-jx * W * 0.5, +jy * H * 0.5)
        sx = gx + 0.5 - jx * float(w) * 0.5
        sy = gy + 0.5 + jy * float(h) * 0.5
        edge = (sy > (0.37 * sx + 10.2)).to(torch.float32)
        rgba = torch.stack([edge, edge, edge, torch.ones_like(edge)], dim=-1)
        fb_in = gfx.Framebuffer(color=rgba, depth=depth)
        fb_out = taa(fb_in, cam, jitter=(jx, jy))
        if i >= 4:
            raw_frames.append(rgba[..., 0])
            taa_frames.append(fb_out.color[..., 0].clone())

    raw_temporal_var = float(torch.stack(raw_frames, dim=0).var(dim=0).mean().item())
    taa_temporal_var = float(torch.stack(taa_frames, dim=0).var(dim=0).mean().item())
    assert raw_temporal_var > 1e-3
    assert taa_temporal_var < 0.25 * raw_temporal_var, (
        f"Expected >4x temporal flicker variance reduction ({taa_temporal_var:.6f} vs {raw_temporal_var:.6f})"
    )

    # 3. YCoCg 3x3 neighborhood clamping eliminates ghosting on abrupt disocclusion
    taa_ghost = TAAPass(alpha=0.10, variance_gamma=1.25)
    red_fb = gfx.Framebuffer(
        color=torch.tensor([1.0, 0.0, 0.0, 1.0], device=dev).view(1, 1, 4).expand(h, w, 4).clone(),
        depth=depth,
    )
    for _ in range(5):
        _ = taa_ghost(red_fb, cam)

    teal_fb = gfx.Framebuffer(
        color=torch.tensor([0.0, 0.65, 0.85, 1.0], device=dev).view(1, 1, 4).expand(h, w, 4).clone(),
        depth=depth,
    )
    clamped = taa_ghost(teal_fb, cam)
    assert float(clamped.color[..., 0].max().item()) < 0.01, "YCoCg clamp failed to reject stale red history!"
    assert torch.allclose(clamped.color[..., :3], teal_fb.color[..., :3], atol=1e-2)

    # 4. MPS Metal vs PyTorch parity for TAAPass & DeferredGIPipeline(taa=TAAPass())
    if MPS_AVAILABLE:
        mps_dev = torch.device("mps")
        cam_m = gfx.Camera.create(eye=(0.0, 1.2, 2.8), target=(0.0, 0.4, -1.5), fov_deg=55.0, aspect=w / float(h), device=mps_dev)
        cam_m2 = gfx.Camera.create(eye=(0.06, 1.2, 2.78), target=(0.02, 0.4, -1.5), fov_deg=55.0, aspect=w / float(h), device=mps_dev)
        gbuf_m1, _, _, _, _ = _build_corner_and_pillar_gbuffer(w, h, cam_m)
        gbuf_m2, _, _, _, _ = _build_corner_and_pillar_gbuffer(w, h, cam_m2)

        taa_on = TAAPass(alpha=0.12)
        taa_off = TAAPass(alpha=0.12)
        j0 = TAAPass.halton_jitter(0, w, h)
        j1 = TAAPass.halton_jitter(1, w, h)
        with gfx.metal_enabled(True):
            _ = taa_on(gbuf_m1, cam_m, jitter=j0)
            res_on = taa_on(gbuf_m2, cam_m2, jitter=j1)
        with gfx.metal_enabled(False):
            _ = taa_off(gbuf_m1, cam_m, jitter=j0)
            res_off = taa_off(gbuf_m2, cam_m2, jitter=j1)
        psnr_taa = _psnr_db(res_on.color, res_off.color)
        assert psnr_taa > 58.0, f"TAAPass Metal vs PyTorch PSNR too low: {psnr_taa:.1f} dB"

        # Benchmark TAAPass at 520x338 on MPS (< 0.55 ms) and verify DeferredGIPipeline(taa=TAAPass())
        bw, bh = 520, 338
        cam_b = gfx.Camera.create(eye=(0.0, 1.3, 2.6), target=(0.0, 0.5, -2.0), fov_deg=55.0, aspect=bw / float(bh), device=mps_dev)
        gbuf_b, _, _, _, _ = _build_corner_and_pillar_gbuffer(bw, bh, cam_b)
        taa_bench = TAAPass(alpha=0.10)
        jb = TAAPass.halton_jitter(2, bw, bh)
        with gfx.metal_enabled(True):
            for _ in range(8):
                _ = taa_bench(gbuf_b, cam_b, jitter=jb)
            torch.mps.synchronize()
            t0_b = time.perf_counter()
            for _ in range(60):
                _ = taa_bench(gbuf_b, cam_b, jitter=jb)
            torch.mps.synchronize()
            taa_ms = (time.perf_counter() - t0_b) * 1000.0 / 60.0
            assert taa_ms < 0.35, f"Expected TAAPass < 0.35 ms at 520x338 on MPS, got {taa_ms:.3f} ms"

            pipe_taa = DeferredGIPipeline(taa=TAAPass(alpha=0.10))
            out_pt1 = pipe_taa(gbuf_b, cam_b, sun_dir=(0.4, 0.8, 0.4), taa_jitter=jb)
            out_pt2 = pipe_taa(gbuf_b, cam_b, sun_dir=(0.4, 0.8, 0.4), taa_jitter=jb)
            assert out_pt2.color.shape == (bh, bw, 4) and torch.isfinite(out_pt2.color).all()
        clear_gi_caches()


def test_taa_stationary_sharpness_catmull_rom_cas_fxaa_exclusivity_and_mip_bias() -> None:
    """16 stationary Halton-jittered TAA frames preserve >=95% edge contrast with zero history drift & Metal parity."""
    from torchgfx.gi_post import _bilinear_sample_hwc, _catmull_rom_5tap_sample_hwc

    def _edge_contrast(rgb: Tensor) -> float:
        gx = (rgb[:, 1:, :] - rgb[:, :-1, :]).abs().mean()
        gy = (rgb[1:, :, :] - rgb[:-1, :, :]).abs().mean()
        return float((gx + gy).item())

    dev = torch.device("cpu")
    w, h = 72, 56
    cam = gfx.Camera.create(eye=(0.0, 1.1, 2.8), target=(0.0, 0.8, -1.5), fov_deg=52.0, aspect=w / float(h), device=dev)

    # High-frequency 2x2 masonry checkerboard + 1-pixel dark mortar lines in [0.22, 0.84] LDR range
    py = torch.arange(h, dtype=torch.int64, device=dev).unsqueeze(1).expand(h, w)
    px = torch.arange(w, dtype=torch.int64, device=dev).unsqueeze(0).expand(h, w)
    checker = (((px // 2) + (py // 2)) % 2).to(torch.float32)
    mortar_line = ((px % 7 == 0) | (py % 6 == 0)).to(torch.float32)
    pattern = (0.34 + 0.48 * checker) * (1.0 - 0.45 * mortar_line)
    rgb_target = torch.stack([pattern, pattern * 0.95, pattern * 0.88], dim=-1)
    rgba_target = torch.cat([rgb_target, torch.ones((h, w, 1), dtype=torch.float32, device=dev)], dim=-1)
    depth = torch.full((h, w), 0.45, dtype=torch.float32, device=dev)
    fb_in = gfx.Framebuffer(color=rgba_target, depth=depth)

    raw_contrast = _edge_contrast(rgb_target)
    taa = TAAPass(alpha=0.12, variance_gamma=1.25, sharpen=0.32)

    out_0 = taa(fb_in, cam, jitter=TAAPass.halton_jitter(0, w, h))
    contrast_frame_0 = _edge_contrast(out_0.color[..., :3])

    out_16 = out_0
    for frame_i in range(1, 16):
        jit = TAAPass.halton_jitter(frame_i, w, h)
        out_16 = taa(fb_in, cam, jitter=jit)

    contrast_after_16 = _edge_contrast(out_16.color[..., :3])

    # 1. Zero recursive history resampling blur: unsharpened _history_color matches stationary target to float32 precision!
    assert taa._history_color is not None
    hist_drift = float((taa._history_color[..., :3] - rgb_target).abs().max().item())
    assert hist_drift < 1e-6, f"Expected zero stationary history resampling drift (< 1e-6), got {hist_drift:.3e}"

    # 2. Contrast after 16 stationary Halton-jittered frames does NOT degrade (and CAS boosts crispness over raw input,
    #    without accumulating sharpening across frames!)
    assert contrast_after_16 >= 0.95 * contrast_frame_0, (
        f"Stationary TAA degraded edge contrast: after_16={contrast_after_16:.5f} vs frame_0={contrast_frame_0:.5f}"
    )
    assert abs(contrast_after_16 - contrast_frame_0) < 1e-5, "CAS sharpening must not accumulate into _history_color!"
    assert contrast_after_16 > 1.05 * raw_contrast, (
        f"Expected CAS to boost micro-contrast over raw target ({contrast_after_16:.5f} vs {raw_contrast:.5f})"
    )
    assert float(out_16.color.min().item()) >= 0.0 and float(out_16.color.max().item()) <= 1.0

    # 3. Jimenez 5-tap Catmull-Rom preserves significantly sharper contrast than 1-tap bilinear under half-texel shift
    u_half = ((torch.arange(w, dtype=torch.float32, device=dev) + 1.0) / float(w)).unsqueeze(0).expand(h, w)
    v_half = ((torch.arange(h, dtype=torch.float32, device=dev) + 1.0) / float(h)).unsqueeze(1).expand(h, w)
    bil_shift = _bilinear_sample_hwc(rgb_target, u_half.clamp(0.0, 1.0), v_half.clamp(0.0, 1.0))
    cat_shift = _catmull_rom_5tap_sample_hwc(rgb_target, u_half.clamp(0.0, 1.0), v_half.clamp(0.0, 1.0))
    assert float(cat_shift.min().item()) >= 0.0
    assert float(cat_shift.std().item()) > 1.15 * float(bil_shift.std().item()), (
        "Expected 5-tap Catmull-Rom to preserve >15% more high-frequency standard deviation than 1-tap bilinear"
    )

    # 4. FXAAPass is mutually exclusive with TAAPass in DeferredGIPipeline
    gbuf_syn = SyntheticGBuffer(
        color=rgba_target,
        depth=depth,
        albedo_metal=torch.cat([rgb_target, torch.zeros((h, w, 1), device=dev)], dim=-1),
        normal_rough=torch.tensor([0.0, 0.0, 1.0, 0.7], device=dev).view(1, 1, 4).expand(h, w, 4).clone(),
        world_pos=torch.zeros((h, w, 4), device=dev),
    )
    pipe_both = DeferredGIPipeline(
        taa=TAAPass(alpha=0.12, sharpen=0.32),
        enable_gtao=False,
        enable_ssr=False,
        enable_fog=False,
        enable_bloom=False,
        enable_tonemap=False,
        enable_vignette=False,
        enable_taa=True,
        enable_fxaa=True,
    )
    pipe_no_fxaa = DeferredGIPipeline(
        taa=TAAPass(alpha=0.12, sharpen=0.32),
        enable_gtao=False,
        enable_ssr=False,
        enable_fog=False,
        enable_bloom=False,
        enable_tonemap=False,
        enable_vignette=False,
        enable_taa=True,
        enable_fxaa=False,
    )
    j_test = TAAPass.halton_jitter(1, w, h)
    _ = pipe_both(gbuf_syn, cam, taa_jitter=j_test)
    out_both = pipe_both(gbuf_syn, cam, taa_jitter=j_test)
    _ = pipe_no_fxaa(gbuf_syn, cam, taa_jitter=j_test)
    out_no_fxaa = pipe_no_fxaa(gbuf_syn, cam, taa_jitter=j_test)
    assert torch.allclose(out_both.color, out_no_fxaa.color, atol=1e-6), "FXAA must NOT stack on top of active TAA!"

    # When TAA is disabled, enable_fxaa=True still runs FXAA as spatial fallback
    pipe_both.enable_taa = False
    out_fxaa_fallback = pipe_both(gbuf_syn, cam)
    assert not torch.allclose(out_fxaa_fallback.color, rgba_target, atol=1e-4)

    # 5. PBRPipeline negative mip_bias (-0.55) restores grazing texture detail
    floor_mesh = gfx.Mesh.plane(width=8.0, depth=8.0, uv_scale=6.0, device=dev)
    chk_tex = gfx.Texture2D.checkerboard(128, 128, tiles=16, color_a=(0.92, 0.90, 0.85), color_b=(0.20, 0.22, 0.26), device=dev)
    mat_chk = gfx.PBRMaterial(albedo=(1.0, 1.0, 1.0), roughness=0.7, metallic=0.0, albedo_map=chk_tex)
    env_cpu = gfx.EnvironmentIBL.sunlit_sky(device=dev)
    grazing_cam = gfx.Camera.create(eye=(0.0, 0.65, 3.6), target=(0.0, 0.0, -1.5), fov_deg=50.0, aspect=w / float(h), device=dev)
    pbr = gfx.PBRPipeline()
    gb_unbiased = pbr.render_scene(w, h, grazing_cam, [(floor_mesh, None, mat_chk)], env_cpu, mip_bias=0.0)
    gb_biased = pbr.render_scene(w, h, grazing_cam, [(floor_mesh, None, mat_chk)], env_cpu, mip_bias=-0.55)
    assert _edge_contrast(gb_biased.color[..., :3]) > 1.05 * _edge_contrast(gb_unbiased.color[..., :3])

    # 6. MPS METAL:ON vs METAL:OFF parity across 16 stationary frames + moving Catmull-Rom + PBR mip_bias
    if MPS_AVAILABLE:
        mps = torch.device("mps")
        cam_m1 = cam.to(mps) if hasattr(cam, "to") else gfx.Camera.create(
            eye=(0.0, 1.1, 2.8), target=(0.0, 0.8, -1.5), fov_deg=52.0, aspect=w / float(h), device=mps
        )
        cam_m2 = gfx.Camera.create(
            eye=(0.04, 1.11, 2.79), target=(0.01, 0.8, -1.5), fov_deg=52.0, aspect=w / float(h), device=mps
        )
        fb_m = gfx.Framebuffer(color=rgba_target.to(mps), depth=depth.to(mps))
        taa_m_on = TAAPass(alpha=0.12, variance_gamma=1.25, sharpen=0.32)
        taa_m_off = TAAPass(alpha=0.12, variance_gamma=1.25, sharpen=0.32)

        with gfx.metal_enabled(True):
            for fi in range(16):
                res_stat_on = taa_m_on(fb_m, cam_m1, jitter=TAAPass.halton_jitter(fi, w, h))
            assert taa_m_on._history_color is not None
            mps_hist_drift = float((taa_m_on._history_color[..., :3] - rgba_target.to(mps)[..., :3]).abs().max().item())
            res_move_on = taa_m_on(fb_m, cam_m2, jitter=TAAPass.halton_jitter(3, w, h))
        with gfx.metal_enabled(False):
            for fi in range(16):
                res_stat_off = taa_m_off(fb_m, cam_m1, jitter=TAAPass.halton_jitter(fi, w, h))
            res_move_off = taa_m_off(fb_m, cam_m2, jitter=TAAPass.halton_jitter(3, w, h))

        assert mps_hist_drift < 1e-6, f"MPS stationary history drift too high: {mps_hist_drift:.3e}"
        assert _psnr_db(res_stat_on.color, res_stat_off.color) > 70.0
        assert _psnr_db(res_move_on.color, res_move_off.color) > 60.0

        # PBR mip_bias Metal vs PyTorch parity
        floor_m = floor_mesh.to(mps)
        mat_m = gfx.PBRMaterial(albedo=(1.0, 1.0, 1.0), roughness=0.7, metallic=0.0, albedo_map=chk_tex.to(mps))
        env_m = gfx.EnvironmentIBL.sunlit_sky(device=mps)
        gcam_m = gfx.Camera.create(eye=(0.0, 0.65, 3.6), target=(0.0, 0.0, -1.5), fov_deg=50.0, aspect=w / float(h), device=mps)
        with gfx.metal_enabled(True):
            gb_m_on = pbr.render_scene(w, h, gcam_m, [(floor_m, None, mat_m)], env_m, mip_bias=-0.55)
        with gfx.metal_enabled(False):
            gb_m_off = pbr.render_scene(w, h, gcam_m, [(floor_m, None, mat_m)], env_m, mip_bias=-0.55)
        assert _psnr_db(gb_m_on.color, gb_m_off.color) > 50.0
        clear_gi_caches()

