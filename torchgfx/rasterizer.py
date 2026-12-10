"""Tile-binned Visibility Buffer rasterizer (hard Z-buffer, analytic silhouette AA & soft modes)."""

from __future__ import annotations

from typing import Any, Callable, Literal
import torch
from torch import Tensor

from . import metal_kernels as _mk
from .resources import Framebuffer, Texture2D


def _edge_fn(ax: Tensor, ay: Tensor, bx: Tensor, by: Tensor, px: Tensor, py: Tensor) -> Tensor:
    """2D signed edge function: > 0 to the right/CCW side in (+X right, +Y down) screen space."""
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax)


def _clip_tris_against_plane(
    clip_pos: Tensor,
    faces: Tensor,
    varyings: dict[str, Tensor],
    face_ids: Tensor,
    dist: Tensor,
) -> tuple[Tensor, Tensor, dict[str, Tensor], Tensor]:
    """Vectorized differentiable Sutherland-Hodgman triangle clipper against half-space `dist >= 0`."""
    dev = clip_pos.device
    num_v = int(clip_pos.shape[0])
    if faces.numel() == 0:
        return clip_pos, faces, varyings, face_ids

    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    in0 = dist[i0] >= 0.0
    in1 = dist[i1] >= 0.0
    in2 = dist[i2] >= 0.0
    n_in = in0.to(torch.int32) + in1.to(torch.int32) + in2.to(torch.int32)

    if bool((n_in == 3).all()):
        return clip_pos, faces, varyings, face_ids

    new_cp_chunks: list[Tensor] = [clip_pos]
    new_var_chunks: dict[str, list[Tensor]] = {
        k: [v] for k, v in varyings.items() if int(v.shape[0]) == num_v
    }
    passthrough_vars: dict[str, Tensor] = {
        k: v for k, v in varyings.items() if int(v.shape[0]) != num_v
    }
    v_cursor = num_v

    out_faces: list[Tensor] = []
    out_fids: list[Tensor] = []

    def _interp_edge(ia: Tensor, ib: Tensor, t: Tensor) -> Tensor:
        nonlocal v_cursor
        n_new = int(ia.shape[0])
        t_col = t.unsqueeze(-1)
        new_cp_chunks.append(clip_pos[ia] + t_col * (clip_pos[ib] - clip_pos[ia]))
        for k, chunks in new_var_chunks.items():
            base_v = varyings[k]
            t_view = t.view(n_new, *([1] * (base_v.ndim - 1)))
            chunks.append(base_v[ia] + t_view * (base_v[ib] - base_v[ia]))
        idxs = torch.arange(v_cursor, v_cursor + n_new, dtype=torch.int64, device=dev)
        v_cursor += n_new
        return idxs

    # 1. All 3 vertices inside
    m3 = n_in == 3
    if bool(m3.any()):
        out_faces.append(faces[m3])
        out_fids.append(face_ids[m3])

    # 2. 1 vertex inside, 2 vertices outside -> 1 clipped CCW triangle
    m1 = n_in == 1
    if bool(m1.any()):
        f1 = faces[m1]
        in0_1, in1_1 = in0[m1], in1[m1]
        f0_1, f1_1, f2_1 = f1[:, 0], f1[:, 1], f1[:, 2]
        ia = torch.where(in0_1, f0_1, torch.where(in1_1, f1_1, f2_1))
        ib = torch.where(in0_1, f1_1, torch.where(in1_1, f2_1, f0_1))
        ic = torch.where(in0_1, f2_1, torch.where(in1_1, f0_1, f1_1))

        da, db, dc = dist[ia], dist[ib], dist[ic]
        t_ab = (da / (da - db).clamp(min=1e-12)).clamp(0.0, 1.0)
        t_ac = (da / (da - dc).clamp(min=1e-12)).clamp(0.0, 1.0)
        idx_ab = _interp_edge(ia, ib, t_ab)
        idx_ac = _interp_edge(ia, ic, t_ac)

        out_faces.append(torch.stack([ia, idx_ab, idx_ac], dim=-1))
        out_fids.append(face_ids[m1])

    # 3. 2 vertices inside, 1 vertex outside -> 2 clipped CCW triangles
    m2 = n_in == 2
    if bool(m2.any()):
        f2 = faces[m2]
        out2_2, out0_2 = ~in2[m2], ~in0[m2]
        f0_2, f1_2, f2_2 = f2[:, 0], f2[:, 1], f2[:, 2]
        ia = torch.where(out2_2, f0_2, torch.where(out0_2, f1_2, f2_2))
        ib = torch.where(out2_2, f1_2, torch.where(out0_2, f2_2, f0_2))
        ic = torch.where(out2_2, f2_2, torch.where(out0_2, f0_2, f1_2))

        da, db, dc = dist[ia], dist[ib], dist[ic]
        t_bc = (db / (db - dc).clamp(min=1e-12)).clamp(0.0, 1.0)
        t_ac = (da / (da - dc).clamp(min=1e-12)).clamp(0.0, 1.0)
        idx_bc = _interp_edge(ib, ic, t_bc)
        idx_ac = _interp_edge(ia, ic, t_ac)

        out_faces.append(torch.stack([ia, ib, idx_bc], dim=-1))
        out_fids.append(face_ids[m2])
        out_faces.append(torch.stack([ia, idx_bc, idx_ac], dim=-1))
        out_fids.append(face_ids[m2])

    if not out_faces:
        empty_fc = torch.empty((0, 3), dtype=torch.int64, device=dev)
        empty_id = torch.empty((0,), dtype=torch.int64, device=dev)
        return clip_pos, empty_fc, varyings, empty_id

    cp_out = torch.cat(new_cp_chunks, dim=0) if len(new_cp_chunks) > 1 else clip_pos
    var_out: dict[str, Tensor] = dict(passthrough_vars)
    for k, chunks in new_var_chunks.items():
        var_out[k] = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
    fc_out = torch.cat(out_faces, dim=0)
    fid_out = torch.cat(out_fids, dim=0)
    return cp_out, fc_out, var_out, fid_out


def _clip_near_plane_pytorch(
    clip_pos: Tensor,
    faces: Tensor,
    varyings: dict[str, Tensor],
    face_ids: Tensor | None = None,
) -> tuple[Tensor, Tensor, dict[str, Tensor], Tensor]:
    """Clip indexed triangles in homogeneous `(x, y, z, w)` space against `z >= 0` and `w >= 1e-5`."""
    dev = clip_pos.device
    f_ids = torch.arange(faces.shape[0], dtype=torch.int64, device=dev) if face_ids is None else face_ids
    if faces.numel() == 0:
        return clip_pos, faces, varyings, f_ids

    v_ok = (clip_pos[:, 2] >= 0.0) & (clip_pos[:, 3] > 1e-5)
    if bool(v_ok[faces].all()):
        return clip_pos, faces, varyings, f_ids

    # Plane 1: WebGPU/Metal [0, 1] NDC near plane z_clip >= 0
    cp1, fc1, var1, fid1 = _clip_tris_against_plane(clip_pos, faces, varyings, f_ids, clip_pos[:, 2])
    if fc1.numel() == 0:
        return cp1, fc1, var1, fid1

    # Plane 2: positive w >= 1e-5 guard for non-standard raw clip matrices
    if not bool((cp1[:, 3] >= 1e-5)[fc1].all()):
        cp1, fc1, var1, fid1 = _clip_tris_against_plane(cp1, fc1, var1, fid1, cp1[:, 3] - 1e-5)
    return cp1, fc1, var1, fid1


def _expand_tile_triangle_pairs(
    active_tri_ids: Tensor,
    tx0: Tensor,
    tx1: Tensor,
    ty0: Tensor,
    ty1: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Expand per-triangle tile AABBs into flat (tri_id, tile_x, tile_y) arrays without Python loops."""
    dev = active_tri_ids.device
    nx = tx1 - tx0 + 1
    ny = ty1 - ty0 + 1
    n_tiles = nx * ny
    total_pairs = int(n_tiles.sum().item())
    if total_pairs == 0:
        empty = torch.empty((0,), dtype=torch.int64, device=dev)
        return empty, empty, empty

    offsets = torch.cumsum(n_tiles, dim=0) - n_tiles
    rep_offsets = torch.repeat_interleave(offsets, n_tiles)
    local_idx = torch.arange(total_pairs, dtype=torch.int64, device=dev) - rep_offsets

    rep_nx = torch.repeat_interleave(nx, n_tiles)
    pair_tx = torch.repeat_interleave(tx0, n_tiles) + torch.remainder(local_idx, rep_nx)
    pair_ty = torch.repeat_interleave(ty0, n_tiles) + torch.div(local_idx, rep_nx, rounding_mode="floor")
    pair_tri = torch.repeat_interleave(active_tri_ids, n_tiles)
    return pair_tri, pair_tx, pair_ty


def rasterize(
    fb: Framebuffer,
    clip_pos: Tensor,
    faces: Tensor,
    varyings: dict[str, Tensor],
    fragment_fn: Callable[[dict[str, Tensor]], Tensor],
    cull: Literal["back", "front", "none"] = "back",
    mode: Literal["hard", "soft"] = "hard",
    depth_test: bool = True,
    depth_write: bool = True,
    blend: Literal["opaque", "alpha"] = "opaque",
    tile_size: int = 16,
    soft_sigma_px: float = 1.25,
    soft_gamma: float = 1e-2,
    soft_halo_px: float = 10.0,
    use_metal: bool = True,
    antialias: bool = False,
    shader: Any | None = None,
    uniforms: dict[str, Any] | None = None,
) -> Framebuffer:
    """Rasterize indexed triangles into a functional Framebuffer with near-plane clipping & optional AA."""
    if faces.numel() == 0:
        return fb

    if mode == "soft":
        return _rasterize_soft(
            fb=fb,
            clip_pos=clip_pos,
            faces=faces,
            varyings=varyings,
            fragment_fn=fragment_fn,
            cull=cull,
            tile_size=tile_size,
            sigma_px=soft_sigma_px,
            gamma=soft_gamma,
            halo_px=soft_halo_px,
        )

    return _rasterize_hard(
        fb=fb,
        clip_pos=clip_pos,
        faces=faces,
        varyings=varyings,
        fragment_fn=fragment_fn,
        cull=cull,
        depth_test=depth_test,
        depth_write=depth_write,
        blend=blend,
        tile_size=tile_size,
        use_metal=use_metal,
        antialias=antialias,
        shader=shader,
        uniforms=uniforms,
    )


def _prepare_screen_triangles(
    clip_pos: Tensor,
    faces: Tensor,
    width: int,
    height: int,
    cull: Literal["back", "front", "none"],
    pad_px: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Project clipped triangles to screen space and filter culled / off-screen faces."""
    dev = clip_pos.device
    v0 = clip_pos[faces[:, 0]]
    v1 = clip_pos[faces[:, 1]]
    v2 = clip_pos[faces[:, 2]]

    w0, w1, w2 = v0[:, 3], v1[:, 3], v2[:, 3]
    in_front = (w0 >= 1e-5) & (w1 >= 1e-5) & (w2 >= 1e-5)

    inv_w0 = 1.0 / w0.clamp(min=1e-6)
    inv_w1 = 1.0 / w1.clamp(min=1e-6)
    inv_w2 = 1.0 / w2.clamp(min=1e-6)

    ndc0 = v0[:, :3] * inv_w0.unsqueeze(-1)
    ndc1 = v1[:, :3] * inv_w1.unsqueeze(-1)
    ndc2 = v2[:, :3] * inv_w2.unsqueeze(-1)

    hw, hh = 0.5 * float(width), 0.5 * float(height)
    sx0, sy0 = (ndc0[:, 0] + 1.0) * hw, (1.0 - ndc0[:, 1]) * hh
    sx1, sy1 = (ndc1[:, 0] + 1.0) * hw, (1.0 - ndc1[:, 1]) * hh
    sx2, sy2 = (ndc2[:, 0] + 1.0) * hw, (1.0 - ndc2[:, 1]) * hh

    z0, z1, z2 = ndc0[:, 2], ndc1[:, 2], ndc2[:, 2]

    area2 = _edge_fn(sx0, sy0, sx1, sy1, sx2, sy2)
    if cull == "back":
        facing_ok = area2 > 1e-7
    elif cull == "front":
        facing_ok = area2 < -1e-7
    else:
        facing_ok = area2.abs() > 1e-7

    min_sx = torch.minimum(torch.minimum(sx0, sx1), sx2) - pad_px
    max_sx = torch.maximum(torch.maximum(sx0, sx1), sx2) + pad_px
    min_sy = torch.minimum(torch.minimum(sy0, sy1), sy2) - pad_px
    max_sy = torch.maximum(torch.maximum(sy0, sy1), sy2) + pad_px
    min_z = torch.minimum(torch.minimum(z0, z1), z2)
    max_z = torch.maximum(torch.maximum(z0, z1), z2)

    on_screen = (
        in_front
        & facing_ok
        & (max_sx >= 0.0)
        & (min_sx < float(width))
        & (max_sy >= 0.0)
        & (min_sy < float(height))
        & (max_z >= -1e-6)
        & (min_z <= 1.0)
    )
    active_ids = torch.nonzero(on_screen, as_tuple=False).squeeze(-1)

    sx = torch.stack([sx0, sx1, sx2], dim=-1)
    sy = torch.stack([sy0, sy1, sy2], dim=-1)
    sz = torch.stack([z0, z1, z2], dim=-1)
    inv_w = torch.stack([inv_w0, inv_w1, inv_w2], dim=-1)
    bounds = torch.stack([min_sx, max_sx, min_sy, max_sy], dim=-1)
    return active_ids, sx, sy, sz, inv_w, area2, bounds, min_z, torch.empty(0, device=dev)


def _interpolate_varyings(
    varyings: dict[str, Tensor],
    tri_verts: Tensor,
    w_bary: Tensor,
) -> dict[str, Tensor]:
    """Interpolate per-vertex varyings across visible triangles using perspective-correct barycentrics."""
    if not varyings:
        return {}

    if len(varyings) > 1:
        names: list[str] = []
        attrs_2d: list[Tensor] = []
        widths: list[int] = []
        v_count: int | None = None
        can_fuse = True
        for name, attr in varyings.items():
            if attr.ndim == 2 and attr.dtype == w_bary.dtype:
                if v_count is None:
                    v_count = int(attr.shape[0])
                elif int(attr.shape[0]) != v_count:
                    can_fuse = False
                    break
                names.append(name)
                attrs_2d.append(attr)
                widths.append(int(attr.shape[1]))
            else:
                can_fuse = False
                break

        if can_fuse:
            packed = torch.cat(attrs_2d, dim=1)
            gathered = packed[tri_verts]
            interp_all = (gathered * w_bary.unsqueeze(-1)).sum(dim=1)
            out: dict[str, Tensor] = {}
            offset = 0
            for name, width_c in zip(names, widths):
                out[name] = interp_all[:, offset : offset + width_c]
                offset += width_c
            return out

    interp_varyings: dict[str, Tensor] = {}
    for name, attr in varyings.items():
        gathered = attr[tri_verts]
        weights = w_bary.view(w_bary.shape[0], 3, *([1] * (gathered.ndim - 2)))
        interp_varyings[name] = (gathered * weights).sum(dim=1)
    return interp_varyings


_SHADER_CLASSES: tuple[type, type, type, type, type] | None = None


def _get_shader_classes() -> tuple[type, type, type, type, type]:
    global _SHADER_CLASSES
    if _SHADER_CLASSES is None:
        from .shader import BlinnPhongShader, Shader, UnlitShader
        from .shadows import DepthOnlyShader, ShadowedBlinnPhongShader

        _SHADER_CLASSES = (
            Shader,
            UnlitShader,
            BlinnPhongShader,
            DepthOnlyShader,
            ShadowedBlinnPhongShader,
        )
    return _SHADER_CLASSES


def _uniforms_or_shader_require_grad(shader_obj: Any, uniforms_dict: dict[str, Any]) -> bool:
    if not torch.is_grad_enabled():
        return False
    if hasattr(shader_obj, "parameters") and any(p.requires_grad for p in shader_obj.parameters()):
        return True
    for uval in uniforms_dict.values():
        if isinstance(uval, Tensor) and uval.requires_grad:
            return True
        if isinstance(uval, Texture2D) and uval.data.requires_grad:
            return True
        for sub_attr in ("depth", "light_vp", "light_dir"):
            sub_t = getattr(uval, sub_attr, None)
            if isinstance(sub_t, Tensor) and sub_t.requires_grad:
                return True
    return False


def _classify_shader_metal_type(shader_obj: Any) -> int | None:
    Shader, UnlitShader, BlinnPhongShader, DepthOnlyShader, ShadowedBlinnPhongShader = _get_shader_classes()
    # Explicit Shader protocol hook (`shader.metal_shader_type()`) when not overridden by custom fragment()
    tp = type(shader_obj)
    if tp is UnlitShader:
        return 0
    if tp is BlinnPhongShader:
        return 1
    if tp is DepthOnlyShader:
        return 2
    if tp is ShadowedBlinnPhongShader:
        return 3
    hook = getattr(shader_obj, "metal_shader_type", None)
    if callable(hook) and tp.fragment in (UnlitShader.fragment, BlinnPhongShader.fragment, Shader.fragment):
        val = hook()
        if isinstance(val, int):
            return val
    return None


def _resolve_standard_shader(
    shader: Any | None,
    uniforms: dict[str, Any] | None,
    fragment_fn: Callable[[dict[str, Tensor]], Tensor],
    clip_pos: Tensor,
    varyings: dict[str, Tensor],
    fb: Framebuffer,
) -> tuple[Any, dict[str, Any], int] | None:
    """Resolve standard built-in shaders cleanly via explicit protocol, with closure fallback for raw callers."""
    if torch.is_grad_enabled():
        if clip_pos.requires_grad or fb.color.requires_grad or fb.depth.requires_grad:
            return None
        if any(v.requires_grad for v in varyings.values()):
            return None

    if shader is not None and uniforms is not None:
        st = _classify_shader_metal_type(shader)
        if st is None or _uniforms_or_shader_require_grad(shader, uniforms):
            return None
        return shader, uniforms, st

    # Fallback closure inspection only for standalone `rasterize(..., fragment_fn=lambda ...)` callers
    closure = getattr(fragment_fn, "__closure__", None)
    code = getattr(fragment_fn, "__code__", None)
    if closure is None or code is None:
        return None

    Shader, _, _, DepthOnlyShader, _ = _get_shader_classes()
    shader_obj: Any | None = None
    uniforms_dict: dict[str, Any] | None = None
    for var_name, cell in zip(code.co_freevars, closure):
        try:
            val = cell.cell_contents
        except ValueError:
            return None
        if var_name == "uniforms" and isinstance(val, dict):
            uniforms_dict = val
        elif isinstance(val, Shader):
            shader_obj = val
        elif hasattr(val, "shader") and isinstance(getattr(val, "shader"), Shader):
            shader_obj = getattr(val, "shader")

    defaults = getattr(fragment_fn, "__defaults__", None)
    if defaults is not None:
        if uniforms_dict is None and len(defaults) == 1 and isinstance(defaults[0], dict):
            uniforms_dict = defaults[0]
        else:
            return None

    if shader_obj is None:
        return None
    if uniforms_dict is None:
        if type(shader_obj) is DepthOnlyShader and defaults is None and len(closure) == 1:
            uniforms_dict = {}
        else:
            return None

    st = _classify_shader_metal_type(shader_obj)
    if st is None or _uniforms_or_shader_require_grad(shader_obj, uniforms_dict):
        return None
    return shader_obj, uniforms_dict, st


def _compute_bary_and_depth(
    clip_pos: Tensor,
    tri_verts: Tensor,
    cov_pix: Tensor,
    width: int,
    height: int,
) -> tuple[Tensor, Tensor]:
    """Differentiably evaluate perspective-correct barycentrics and NDC depth on visible pixels."""
    inv_w_all = 1.0 / clip_pos[:, 3].clamp(min=1e-6)
    ndc_all = clip_pos[:, :3] * inv_w_all.unsqueeze(-1)
    hw, hh = 0.5 * float(width), 0.5 * float(height)
    sx_all = (ndc_all[:, 0] + 1.0) * hw
    sy_all = (1.0 - ndc_all[:, 1]) * hh
    sz_all = ndc_all[:, 2]

    v_sx = sx_all[tri_verts]
    v_sy = sy_all[tri_verts]
    v_sz = sz_all[tri_verts]
    v_inv_w = inv_w_all[tri_verts]
    v_area2 = _edge_fn(v_sx[:, 0], v_sy[:, 0], v_sx[:, 1], v_sy[:, 1], v_sx[:, 2], v_sy[:, 2])
    v_inv_area = 1.0 / v_area2

    cov_py = torch.div(cov_pix, width, rounding_mode="floor")
    cov_px = torch.remainder(cov_pix, width)
    px_f = cov_px.to(torch.float32) + 0.5
    py_f = cov_py.to(torch.float32) + 0.5

    b0 = _edge_fn(v_sx[:, 1], v_sy[:, 1], v_sx[:, 2], v_sy[:, 2], px_f, py_f) * v_inv_area
    b1 = _edge_fn(v_sx[:, 2], v_sy[:, 2], v_sx[:, 0], v_sy[:, 0], px_f, py_f) * v_inv_area
    b2 = 1.0 - b0 - b1

    exact_depth = (b0 * v_sz[:, 0] + b1 * v_sz[:, 1] + b2 * v_sz[:, 2]).clamp(0.0, 1.0)
    p0 = b0 * v_inv_w[:, 0]
    p1 = b1 * v_inv_w[:, 1]
    p2 = b2 * v_inv_w[:, 2]
    p_sum = (p0 + p1 + p2).clamp(min=1e-8)
    w_bary = torch.stack([p0 / p_sum, p1 / p_sum, p2 / p_sum], dim=-1)
    return w_bary, exact_depth


class _MetalVisBaryFn(torch.autograd.Function):
    """Custom `autograd.Function` executing prefix-sum Metal Visibility Buffer forward + exact analytical backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        clip_pos: Tensor,
        faces: Tensor,
        init_depth: Tensor,
        width: int,
        height: int,
        cull: str,
        depth_test: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        vis_tri_2d, bary_flat, metal_depth = _mk._metal_rasterize_vis_impl(
            clip_pos=clip_pos,
            faces=faces,
            init_depth=init_depth,
            width=width,
            height=height,
            cull=cull,
            depth_test=depth_test,
            emit_depth=True,
            clone_bary=False,
        )
        win_tri_flat = vis_tri_2d.reshape(-1)
        cov_pix = torch.nonzero(win_tri_flat >= 0, as_tuple=False).squeeze(-1)
        ctx.width = width
        ctx.height = height

        if cov_pix.numel() == 0:
            ctx.has_cov = False
            empty_b = torch.empty((0, 3), dtype=torch.float32, device=clip_pos.device)
            empty_d = torch.empty((0,), dtype=torch.float32, device=clip_pos.device)
            ctx.mark_non_differentiable(vis_tri_2d, cov_pix)
            return vis_tri_2d, cov_pix, empty_b, empty_d

        ctx.has_cov = True
        cov_tri = win_tri_flat[cov_pix]
        tri_verts = faces[cov_tri]
        if clip_pos.requires_grad:
            with torch.no_grad():
                w_bary, exact_depth = _compute_bary_and_depth(clip_pos.detach(), tri_verts, cov_pix, width, height)
            ctx.save_for_backward(clip_pos.detach(), tri_verts, cov_pix)
        else:
            w_bary = bary_flat[cov_pix].clone()
            assert metal_depth is not None
            exact_depth = metal_depth.reshape(-1)[cov_pix].clone()

        ctx.mark_non_differentiable(vis_tri_2d, cov_pix)
        return vis_tri_2d, cov_pix, w_bary, exact_depth

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        _grad_vis: Tensor | None,
        _grad_cov_pix: Tensor | None,
        grad_w_bary: Tensor | None,
        grad_exact_depth: Tensor | None,
    ) -> tuple[Tensor | None, None, None, None, None, None, None]:
        if not ctx.needs_input_grad[0] or not ctx.has_cov:
            return None, None, None, None, None, None, None
        if grad_w_bary is None and grad_exact_depth is None:
            return None, None, None, None, None, None, None

        clip_pos_det, tri_verts, cov_pix = ctx.saved_tensors
        unique_v, inv_tri_v = torch.unique(tri_verts.reshape(-1), return_inverse=True)
        local_tri_verts = inv_tri_v.reshape(-1, 3)

        with torch.enable_grad():
            sub_cp = clip_pos_det[unique_v].detach().requires_grad_(True)
            wb, ed = _compute_bary_and_depth(sub_cp, local_tri_verts, cov_pix, ctx.width, ctx.height)
            outputs: list[Tensor] = []
            grad_outputs: list[Tensor] = []
            if grad_w_bary is not None:
                outputs.append(wb)
                grad_outputs.append(grad_w_bary)
            if grad_exact_depth is not None:
                outputs.append(ed)
                grad_outputs.append(grad_exact_depth)
            (sub_grad,) = torch.autograd.grad(outputs, (sub_cp,), grad_outputs, allow_unused=True)

        grad_cp = torch.zeros_like(clip_pos_det)
        if sub_grad is not None:
            grad_cp.index_add_(0, unique_v, sub_grad)
        return grad_cp, None, None, None, None, None, None


def _antialias_silhouette_edges(
    color_2d: Tensor,
    depth_2d: Tensor,
    draw_vis_2d: Tensor,
    clip_pos: Tensor,
    faces: Tensor,
) -> Tensor:
    """`nvdiffrast`-style analytic silhouette & depth-discontinuity edge antialiasing (`O(perimeter)`)."""
    height, width = int(color_2d.shape[0]), int(color_2d.shape[1])
    if height < 2 and width < 2:
        return color_2d

    dev = color_2d.device
    num_pix = height * width
    inv_w = 1.0 / clip_pos[:, 3].clamp(min=1e-6)
    hw, hh = 0.5 * float(width), 0.5 * float(height)
    sx_all = (clip_pos[:, 0] * inv_w + 1.0) * hw
    sy_all = (1.0 - clip_pos[:, 1] * inv_w) * hh

    flat_col = color_2d.reshape(num_pix, 4)
    delta_accum = torch.zeros((num_pix, 4), dtype=color_2d.dtype, device=dev)
    hit_counts = torch.zeros((num_pix, 1), dtype=color_2d.dtype, device=dev)

    def _process_neighbor_axis(is_horizontal: bool) -> None:
        nonlocal delta_accum, hit_counts
        if is_horizontal:
            if width < 2:
                return
            vis_p = draw_vis_2d[:, :-1]
            vis_q = draw_vis_2d[:, 1:]
            dep_p = depth_2d[:, :-1]
            dep_q = depth_2d[:, 1:]
        else:
            if height < 2:
                return
            vis_p = draw_vis_2d[:-1, :]
            vis_q = draw_vis_2d[1:, :]
            dep_p = depth_2d[:-1, :]
            dep_q = depth_2d[1:, :]

        disc = (vis_p != vis_q) & ((vis_p >= 0) | (vis_q >= 0))
        if not bool(disc.any()):
            return

        py_k, px_k = torch.nonzero(disc, as_tuple=True)
        vp = vis_p[py_k, px_k]
        vq = vis_q[py_k, px_k]
        dp = dep_p[py_k, px_k]
        dq = dep_q[py_k, px_k]

        p_is_fg = (vp >= 0) & ((vq < 0) | (dp <= dq))
        tri_fg = torch.where(p_is_fg, vp, vq)

        px_f = px_k.to(torch.float32)
        py_f = py_k.to(torch.float32)
        if is_horizontal:
            in_x = torch.where(p_is_fg, px_f + 0.5, px_f + 1.5)
            out_x = torch.where(p_is_fg, px_f + 1.5, px_f + 0.5)
            in_y = py_f + 0.5
            out_y = py_f + 0.5
            pix_in = py_k * width + torch.where(p_is_fg, px_k, px_k + 1)
            pix_out = py_k * width + torch.where(p_is_fg, px_k + 1, px_k)
        else:
            in_x = px_f + 0.5
            out_x = px_f + 0.5
            in_y = torch.where(p_is_fg, py_f + 0.5, py_f + 1.5)
            out_y = torch.where(p_is_fg, py_f + 1.5, py_f + 0.5)
            pix_in = torch.where(p_is_fg, py_k, py_k + 1) * width + px_k
            pix_out = torch.where(p_is_fg, py_k + 1, py_k) * width + px_k

        tv = faces[tri_fg]
        vx = sx_all[tv]
        vy = sy_all[tv]
        area2 = _edge_fn(vx[:, 0], vy[:, 0], vx[:, 1], vy[:, 1], vx[:, 2], vy[:, 2])
        orient = torch.where(area2 >= 0.0, torch.ones_like(area2), -torch.ones_like(area2))

        alphas: list[Tensor] = []
        sentinel = torch.full_like(orient, 2.0)
        for e in range(3):
            ne = (e + 1) % 3
            d_in = orient * _edge_fn(vx[:, e], vy[:, e], vx[:, ne], vy[:, ne], in_x, in_y)
            d_out = orient * _edge_fn(vx[:, e], vy[:, e], vx[:, ne], vy[:, ne], out_x, out_y)
            crosses = (d_in >= -1e-3) & (d_out <= 1e-3) & ((d_in - d_out) > 1e-6)
            a_e = (d_in / (d_in - d_out).clamp(min=1e-6)).clamp(0.0, 1.0)
            alphas.append(torch.where(crosses, a_e, sentinel))

        alpha = torch.minimum(torch.minimum(alphas[0], alphas[1]), alphas[2])
        valid = alpha <= 1.0
        if not bool(valid.any()):
            return

        alpha_v = alpha[valid]
        p_in_v = pix_in[valid]
        p_out_v = pix_out[valid]
        c_diff = flat_col[p_in_v] - flat_col[p_out_v]

        # Symmetric boundary coverage shift around pixel midline alpha == 0.5
        expand_mask = alpha_v >= 0.5
        target_pix = torch.where(expand_mask, p_out_v, p_in_v)
        delta = (alpha_v - 0.5).unsqueeze(-1) * c_diff

        delta_accum = delta_accum.scatter_add(0, target_pix.unsqueeze(-1).expand(-1, 4), delta)
        ones = torch.ones((target_pix.shape[0], 1), dtype=color_2d.dtype, device=dev)
        hit_counts = hit_counts.scatter_add(0, target_pix.unsqueeze(-1), ones)

    _process_neighbor_axis(True)
    _process_neighbor_axis(False)

    denom = hit_counts.clamp(min=1.0)
    aa_flat = (flat_col + delta_accum / denom).clamp(0.0, 1e6)
    return aa_flat.reshape(height, width, 4)


def _rasterize_hard_metal(
    fb: Framebuffer,
    clip_pos: Tensor,
    faces: Tensor,
    varyings: dict[str, Tensor],
    fragment_fn: Callable[[dict[str, Tensor]], Tensor],
    cull: Literal["back", "front", "none"],
    depth_test: bool,
    depth_write: bool,
    blend: Literal["opaque", "alpha"],
    antialias: bool,
    shader: Any | None,
    uniforms: dict[str, Any] | None,
) -> Framebuffer:
    """MPS Metal fast path for Visibility Buffer rasterization + custom-autograd / deferred shading."""
    if not antialias:
        std_info = _resolve_standard_shader(shader, uniforms, fragment_fn, clip_pos, varyings, fb)
        if std_info is not None:
            shader_obj, uniforms_dict, shader_type = std_info
            fused = _mk.metal_rasterize_and_shade_standard(
                fb_color=fb.color,
                fb_depth=fb.depth,
                fb_vis_tri_id=fb.vis_tri_id,
                clip_pos=clip_pos,
                faces=faces,
                varyings=varyings,
                shader=shader_obj,
                uniforms=uniforms_dict,
                shader_type=shader_type,
                cull=cull,
                depth_test=depth_test,
                depth_write=depth_write,
                blend=blend,
            )
            if fused is not None:
                out_col, out_d, out_vis = fused
                return Framebuffer(color=out_col, depth=out_d, vis_tri_id=out_vis)

    height, width = fb.height, fb.width
    cp_c, faces_c, varyings_c, orig_fids = _clip_near_plane_pytorch(clip_pos, faces, varyings)
    if faces_c.numel() == 0:
        return fb

    draw_vis_2d, cov_pix, w_bary, exact_depth = _MetalVisBaryFn.apply(
        cp_c,
        faces_c,
        fb.depth,
        width,
        height,
        cull,
        depth_test,
    )
    if cov_pix.numel() == 0:
        return fb

    win_local_flat = draw_vis_2d.reshape(-1)
    cov_local_tri = win_local_flat[cov_pix]
    tri_verts = faces_c[cov_local_tri]

    interp_varyings = _interpolate_varyings(varyings_c, tri_verts, w_bary)
    shaded = fragment_fn(interp_varyings)
    if shaded.shape[-1] == 3:
        shaded = torch.cat([shaded, torch.ones_like(shaded[..., :1])], dim=-1)

    flat_color = fb.color.reshape(-1, 4)
    if blend == "alpha":
        alpha = shaded[:, 3:4].clamp(0.0, 1.0)
        blended_rgb = alpha * shaded[:, :3] + (1.0 - alpha) * flat_color[cov_pix, :3]
        blended_a = alpha + (1.0 - alpha) * flat_color[cov_pix, 3:4]
        shaded_out = torch.cat([blended_rgb, blended_a], dim=-1)
    else:
        shaded_out = shaded

    new_color_2d = flat_color.scatter(0, cov_pix.unsqueeze(1).expand(-1, 4), shaded_out).reshape(height, width, 4)
    if depth_write:
        new_depth = fb.depth.reshape(-1).scatter(0, cov_pix, exact_depth).reshape(height, width)
    else:
        new_depth = fb.depth.clone()

    if antialias:
        aa_depth = fb.depth.reshape(-1).scatter(0, cov_pix, exact_depth).reshape(height, width)
        new_color_2d = _antialias_silhouette_edges(new_color_2d, aa_depth, draw_vis_2d, cp_c, faces_c)

    # Map local clipped sub-triangle IDs back to original mesh triangle IDs & preserve prior draws
    orig_draw_vis_flat = torch.where(
        win_local_flat >= 0,
        orig_fids[win_local_flat.clamp(min=0)],
        torch.full_like(win_local_flat, -1),
    )
    orig_draw_vis_2d = orig_draw_vis_flat.reshape(height, width)
    if fb.vis_tri_id is not None:
        final_vis = torch.where(orig_draw_vis_2d >= 0, orig_draw_vis_2d, fb.vis_tri_id)
    else:
        final_vis = orig_draw_vis_2d

    return Framebuffer(
        color=new_color_2d,
        depth=new_depth,
        vis_tri_id=final_vis,
    )


def _rasterize_hard(
    fb: Framebuffer,
    clip_pos: Tensor,
    faces: Tensor,
    varyings: dict[str, Tensor],
    fragment_fn: Callable[[dict[str, Tensor]], Tensor],
    cull: Literal["back", "front", "none"],
    depth_test: bool,
    depth_write: bool,
    blend: Literal["opaque", "alpha"],
    tile_size: int = 16,
    use_metal: bool = True,
    antialias: bool = False,
    shader: Any | None = None,
    uniforms: dict[str, Any] | None = None,
) -> Framebuffer:
    dev = fb.device
    height, width = fb.height, fb.width
    assert faces.shape[0] < 0x7FFFFFFF, "Visibility buffer supports up to 2^31 - 1 faces per draw."

    if use_metal and _mk.METAL_ENABLED and dev.type == "mps" and torch.backends.mps.is_available():
        return _rasterize_hard_metal(
            fb=fb,
            clip_pos=clip_pos,
            faces=faces,
            varyings=varyings,
            fragment_fn=fragment_fn,
            cull=cull,
            depth_test=depth_test,
            depth_write=depth_write,
            blend=blend,
            antialias=antialias,
            shader=shader,
            uniforms=uniforms,
        )

    cp_c, faces_c, varyings_c, orig_fids = _clip_near_plane_pytorch(clip_pos, faces, varyings)
    num_clipped_faces = int(faces_c.shape[0])
    if num_clipped_faces == 0:
        return fb

    active_ids, sx, sy, sz, inv_w, area2, bounds, _, _ = _prepare_screen_triangles(
        cp_c, faces_c, width, height, cull=cull, pad_px=0.0
    )
    if active_ids.numel() == 0:
        return fb

    num_tx = (width + tile_size - 1) // tile_size
    num_ty = (height + tile_size - 1) // tile_size

    act_bounds = bounds[active_ids]
    tx0 = torch.div(act_bounds[:, 0].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_tx - 1)
    tx1 = torch.div(act_bounds[:, 1].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_tx - 1)
    ty0 = torch.div(act_bounds[:, 2].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_ty - 1)
    ty1 = torch.div(act_bounds[:, 3].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_ty - 1)

    pair_tri, pair_tx, pair_ty = _expand_tile_triangle_pairs(active_ids, tx0, tx1, ty0, ty1)
    if pair_tri.numel() == 0:
        return fb

    sentinel_tri = 0x7FFFFFFF
    depth_scale = 1_000_000_000.0
    if depth_test:
        init_d = (fb.depth.reshape(-1).clamp(0.0, 1.0) * depth_scale).to(torch.int64)
    else:
        init_d = torch.full((height * width,), int(depth_scale), dtype=torch.int64, device=dev)
    vis_key = (init_d << 32) | sentinel_tri

    ly = torch.arange(tile_size, dtype=torch.int64, device=dev)
    lx = torch.arange(tile_size, dtype=torch.int64, device=dev)
    gly, glx = torch.meshgrid(ly, lx, indexing="ij")
    gly_flat = gly.reshape(1, -1)
    glx_flat = glx.reshape(1, -1)

    chunk_size = 16384
    with torch.no_grad():
        sx_det, sy_det, sz_det, area2_det = sx.detach(), sy.detach(), sz.detach(), area2.detach()
        orig_fids_det = orig_fids.detach()
        for start in range(0, pair_tri.numel(), chunk_size):
            end = min(start + chunk_size, pair_tri.numel())
            c_tri = pair_tri[start:end]
            c_tx = pair_tx[start:end].unsqueeze(1)
            c_ty = pair_ty[start:end].unsqueeze(1)

            px_i = c_tx * tile_size + glx_flat
            py_i = c_ty * tile_size + gly_flat
            in_bounds = (px_i < width) & (py_i < height)

            px = px_i.to(torch.float32) + 0.5
            py = py_i.to(torch.float32) + 0.5

            t_sx = sx_det[c_tri]
            t_sy = sy_det[c_tri]
            t_sz = sz_det[c_tri]
            inv_area = (1.0 / area2_det[c_tri]).unsqueeze(1)

            e0 = _edge_fn(t_sx[:, 1:2], t_sy[:, 1:2], t_sx[:, 2:3], t_sy[:, 2:3], px, py) * inv_area
            e1 = _edge_fn(t_sx[:, 2:3], t_sy[:, 2:3], t_sx[:, 0:1], t_sy[:, 0:1], px, py) * inv_area
            e2 = 1.0 - e0 - e1

            inside = in_bounds & (e0 >= -1e-6) & (e1 >= -1e-6) & (e2 >= -1e-6)
            if not inside.any():
                continue

            z_interp = e0 * t_sz[:, 0:1] + e1 * t_sz[:, 1:2] + e2 * t_sz[:, 2:3]
            inside = inside & (z_interp >= -1e-6) & (z_interp <= 1.0)
            if not inside.any():
                continue

            hit_pair_idx, hit_local_idx = torch.nonzero(inside, as_tuple=True)
            hit_px = px_i[hit_pair_idx, hit_local_idx]
            hit_py = py_i[hit_pair_idx, hit_local_idx]
            hit_pix = hit_py * width + hit_px
            hit_z = z_interp[hit_pair_idx, hit_local_idx]
            hit_tri = c_tri[hit_pair_idx]

            z_quant = (hit_z.clamp(0.0, 1.0) * depth_scale).to(torch.int64)
            # Encode clipped local tri index in low 31 bits (tie-breaking on original fid aligns with Metal)
            _ = orig_fids_det
            keys = (z_quant << 32) | hit_tri
            vis_key.scatter_reduce_(0, hit_pix, keys, reduce="amin", include_self=True)

    win_local_flat = vis_key & sentinel_tri
    covered_mask = win_local_flat < num_clipped_faces
    if not covered_mask.any():
        return fb

    cov_pix = torch.nonzero(covered_mask, as_tuple=False).squeeze(-1)
    cov_local_tri = win_local_flat[cov_pix]
    cov_py = torch.div(cov_pix, width, rounding_mode="floor")
    cov_px = torch.remainder(cov_pix, width)

    px_f = cov_px.to(torch.float32) + 0.5
    py_f = cov_py.to(torch.float32) + 0.5

    v_sx = sx[cov_local_tri]
    v_sy = sy[cov_local_tri]
    v_sz = sz[cov_local_tri]
    v_inv_w = inv_w[cov_local_tri]
    v_inv_area = 1.0 / area2[cov_local_tri]

    b0 = _edge_fn(v_sx[:, 1], v_sy[:, 1], v_sx[:, 2], v_sy[:, 2], px_f, py_f) * v_inv_area
    b1 = _edge_fn(v_sx[:, 2], v_sy[:, 2], v_sx[:, 0], v_sy[:, 0], px_f, py_f) * v_inv_area
    b2 = 1.0 - b0 - b1

    exact_depth = (b0 * v_sz[:, 0] + b1 * v_sz[:, 1] + b2 * v_sz[:, 2]).clamp(0.0, 1.0)

    p0 = b0 * v_inv_w[:, 0]
    p1 = b1 * v_inv_w[:, 1]
    p2 = b2 * v_inv_w[:, 2]
    p_sum = (p0 + p1 + p2).clamp(min=1e-8)
    w_bary = torch.stack([p0 / p_sum, p1 / p_sum, p2 / p_sum], dim=-1)

    tri_verts = faces_c[cov_local_tri]
    interp_varyings = _interpolate_varyings(varyings_c, tri_verts, w_bary)

    shaded = fragment_fn(interp_varyings)
    if shaded.shape[-1] == 3:
        shaded = torch.cat([shaded, torch.ones_like(shaded[..., :1])], dim=-1)

    flat_color = fb.color.reshape(-1, 4)
    if blend == "alpha":
        alpha = shaded[:, 3:4].clamp(0.0, 1.0)
        blended_rgb = alpha * shaded[:, :3] + (1.0 - alpha) * flat_color[cov_pix, :3]
        blended_a = alpha + (1.0 - alpha) * flat_color[cov_pix, 3:4]
        shaded_out = torch.cat([blended_rgb, blended_a], dim=-1)
    else:
        shaded_out = shaded

    new_color_2d = flat_color.scatter(0, cov_pix.unsqueeze(1).expand(-1, 4), shaded_out).reshape(height, width, 4)
    if depth_write:
        new_depth = fb.depth.reshape(-1).scatter(0, cov_pix, exact_depth).reshape(height, width)
    else:
        new_depth = fb.depth.clone()

    draw_local_vis_2d = torch.where(covered_mask, win_local_flat, torch.full_like(win_local_flat, -1)).reshape(
        height, width
    )
    if antialias:
        aa_depth = fb.depth.reshape(-1).scatter(0, cov_pix, exact_depth).reshape(height, width)
        new_color_2d = _antialias_silhouette_edges(new_color_2d, aa_depth, draw_local_vis_2d, cp_c, faces_c)

    orig_draw_vis_flat = torch.where(
        covered_mask,
        orig_fids[win_local_flat.clamp(0, num_clipped_faces - 1)],
        torch.full_like(win_local_flat, -1),
    )
    orig_draw_vis_2d = orig_draw_vis_flat.reshape(height, width)
    if fb.vis_tri_id is not None:
        final_vis = torch.where(orig_draw_vis_2d >= 0, orig_draw_vis_2d, fb.vis_tri_id)
    else:
        final_vis = orig_draw_vis_2d

    return Framebuffer(
        color=new_color_2d,
        depth=new_depth,
        vis_tri_id=final_vis,
    )


def _signed_tri_dist_sq(
    px: Tensor,
    py: Tensor,
    t_sx: Tensor,
    t_sy: Tensor,
    inside: Tensor,
) -> Tensor:
    """Compute signed squared pixel distance from (px, py) to 2D triangle edges (+ inside, - outside)."""
    min_d2: Tensor | None = None
    for i in range(3):
        j = (i + 1) % 3
        ax, ay = t_sx[:, i : i + 1], t_sy[:, i : i + 1]
        bx, by = t_sx[:, j : j + 1], t_sy[:, j : j + 1]
        abx, aby = bx - ax, by - ay
        len_sq = (abx * abx + aby * aby).clamp(min=1e-6)
        t_proj = (((px - ax) * abx + (py - ay) * aby) / len_sq).clamp(0.0, 1.0)
        cx = ax + t_proj * abx
        cy = ay + t_proj * aby
        d2 = (px - cx) ** 2 + (py - cy) ** 2
        min_d2 = d2 if min_d2 is None else torch.minimum(min_d2, d2)
    assert min_d2 is not None
    return torch.where(inside, min_d2, -min_d2)


def _rasterize_soft(
    fb: Framebuffer,
    clip_pos: Tensor,
    faces: Tensor,
    varyings: dict[str, Tensor],
    fragment_fn: Callable[[dict[str, Tensor]], Tensor],
    cull: Literal["back", "front", "none"],
    tile_size: int,
    sigma_px: float,
    gamma: float,
    halo_px: float,
) -> Framebuffer:
    """Differentiable SoftRas-style tile-binned rasterizer with near-plane clipping & smooth silhouette gradients."""
    dev = fb.device
    height, width = fb.height, fb.width
    num_pixels = height * width

    cp_c, faces_c, varyings_c, _ = _clip_near_plane_pytorch(clip_pos, faces, varyings)
    if faces_c.numel() == 0:
        return fb

    active_ids, sx, sy, sz, inv_w, area2, bounds, _, _ = _prepare_screen_triangles(
        cp_c, faces_c, width, height, cull=cull, pad_px=halo_px
    )
    if active_ids.numel() == 0:
        return fb

    num_tx = (width + tile_size - 1) // tile_size
    num_ty = (height + tile_size - 1) // tile_size

    act_bounds = bounds[active_ids]
    tx0 = torch.div(act_bounds[:, 0].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_tx - 1)
    tx1 = torch.div(act_bounds[:, 1].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_tx - 1)
    ty0 = torch.div(act_bounds[:, 2].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_ty - 1)
    ty1 = torch.div(act_bounds[:, 3].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_ty - 1)

    pair_tri, pair_tx, pair_ty = _expand_tile_triangle_pairs(active_ids, tx0, tx1, ty0, ty1)
    if pair_tri.numel() == 0:
        return fb

    ly = torch.arange(tile_size, dtype=torch.int64, device=dev)
    lx = torch.arange(tile_size, dtype=torch.int64, device=dev)
    gly, glx = torch.meshgrid(ly, lx, indexing="ij")
    gly_flat = gly.reshape(1, -1)
    glx_flat = glx.reshape(1, -1)

    sigma_sq = max(sigma_px * sigma_px, 1e-4)

    all_pix: list[Tensor] = []
    all_prob: list[Tensor] = []
    all_z: list[Tensor] = []
    all_rgba: list[Tensor] = []

    chunk_size = 4096
    for start in range(0, pair_tri.numel(), chunk_size):
        end = min(start + chunk_size, pair_tri.numel())
        c_tri = pair_tri[start:end]
        c_tx = pair_tx[start:end].unsqueeze(1)
        c_ty = pair_ty[start:end].unsqueeze(1)

        px_i = c_tx * tile_size + glx_flat
        py_i = c_ty * tile_size + gly_flat
        in_bounds = (px_i < width) & (py_i < height)

        px = px_i.to(torch.float32) + 0.5
        py = py_i.to(torch.float32) + 0.5

        t_sx = sx[c_tri]
        t_sy = sy[c_tri]
        t_sz = sz[c_tri]
        t_inv_w = inv_w[c_tri]
        inv_area = (1.0 / area2[c_tri]).unsqueeze(1)

        b0 = _edge_fn(t_sx[:, 1:2], t_sy[:, 1:2], t_sx[:, 2:3], t_sy[:, 2:3], px, py) * inv_area
        b1 = _edge_fn(t_sx[:, 2:3], t_sy[:, 2:3], t_sx[:, 0:1], t_sy[:, 0:1], px, py) * inv_area
        b2 = 1.0 - b0 - b1

        inside = (b0 >= 0.0) & (b1 >= 0.0) & (b2 >= 0.0)
        signed_d2 = _signed_tri_dist_sq(px, py, t_sx, t_sy, inside)
        prob = torch.sigmoid(signed_d2 / sigma_sq)

        z_raw = b0 * t_sz[:, 0:1] + b1 * t_sz[:, 1:2] + b2 * t_sz[:, 2:3]
        keep = in_bounds & (prob > 1e-3) & (z_raw >= -1e-5) & (z_raw <= 1.0 + 1e-5)
        if not keep.any():
            continue

        hp, hl = torch.nonzero(keep, as_tuple=True)
        hit_pix = py_i[hp, hl] * width + px_i[hp, hl]
        hit_prob = prob[hp, hl]
        hit_tri = c_tri[hp]

        hb0 = b0[hp, hl].clamp(min=0.0)
        hb1 = b1[hp, hl].clamp(min=0.0)
        hb2 = b2[hp, hl].clamp(min=0.0)
        hb_sum = (hb0 + hb1 + hb2).clamp(min=1e-6)
        hb0, hb1, hb2 = hb0 / hb_sum, hb1 / hb_sum, hb2 / hb_sum

        hs_z = t_sz[hp]
        hit_z = (hb0 * hs_z[:, 0] + hb1 * hs_z[:, 1] + hb2 * hs_z[:, 2]).clamp(0.0, 1.0)

        hs_inv_w = t_inv_w[hp]
        p0 = hb0 * hs_inv_w[:, 0]
        p1 = hb1 * hs_inv_w[:, 1]
        p2 = hb2 * hs_inv_w[:, 2]
        p_sum = (p0 + p1 + p2).clamp(min=1e-8)
        w_bary = torch.stack([p0 / p_sum, p1 / p_sum, p2 / p_sum], dim=-1)

        tri_verts = faces_c[hit_tri]
        frag_vars = _interpolate_varyings(varyings_c, tri_verts, w_bary)

        rgba = fragment_fn(frag_vars)
        if rgba.shape[-1] == 3:
            rgba = torch.cat([rgba, torch.ones_like(rgba[..., :1])], dim=-1)

        all_pix.append(hit_pix)
        all_prob.append(hit_prob)
        all_z.append(hit_z)
        all_rgba.append(rgba)

    if not all_pix:
        return fb

    pix_idx = torch.cat(all_pix, dim=0)
    probs = torch.cat(all_prob, dim=0)
    z_vals = torch.cat(all_z, dim=0)
    rgbas = torch.cat(all_rgba, dim=0)

    eff_prob = (probs * rgbas[:, 3].clamp(0.0, 1.0)).clamp(1e-6, 1.0 - 1e-6)

    log_trans = torch.zeros((num_pixels,), dtype=torch.float32, device=dev)
    log_trans = log_trans.scatter_add(0, pix_idx, torch.log(1.0 - eff_prob))
    fg_coverage = 1.0 - torch.exp(log_trans)

    logits = torch.log(eff_prob) + (1.0 - z_vals) / max(gamma, 1e-5)
    max_logit = torch.full((num_pixels,), -1e9, dtype=torch.float32, device=dev)
    max_logit.scatter_reduce_(0, pix_idx, logits.detach(), reduce="amax", include_self=True)

    exp_w = torch.exp(logits - max_logit[pix_idx])
    denom = torch.zeros((num_pixels,), dtype=torch.float32, device=dev).scatter_add(0, pix_idx, exp_w)
    norm_w = exp_w / denom[pix_idx].clamp(min=1e-8)

    fg_rgb = torch.zeros((num_pixels, 3), dtype=torch.float32, device=dev)
    fg_rgb = fg_rgb.scatter_add(0, pix_idx.unsqueeze(1).expand(-1, 3), norm_w.unsqueeze(1) * rgbas[:, :3])

    fg_depth = torch.zeros((num_pixels,), dtype=torch.float32, device=dev)
    fg_depth = fg_depth.scatter_add(0, pix_idx, norm_w * z_vals)

    bg_flat = fb.color.reshape(num_pixels, 4)
    cov_col = fg_coverage.unsqueeze(1)
    out_rgb = cov_col * fg_rgb + (1.0 - cov_col) * bg_flat[:, :3]
    out_a = fg_coverage + (1.0 - fg_coverage) * bg_flat[:, 3]
    out_color = torch.cat([out_rgb, out_a.unsqueeze(1)], dim=1).reshape(height, width, 4)
    out_depth = (fg_coverage * fg_depth + (1.0 - fg_coverage) * fb.depth.reshape(num_pixels)).reshape(height, width)

    return Framebuffer(color=out_color, depth=out_depth, vis_tri_id=fb.vis_tri_id)
