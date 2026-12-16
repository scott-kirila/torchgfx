"""glTF 2.0 (`.glb` / `.gltf`) Mesh + PBR Material I/O and Radiance `.hdr` Environment Loader.

Provides zero-extra-dependency asset loading and export for TorchGFX:
- `load_gltf(path, device=None)` / `load_glb(path, device=None)`:
  Parses binary `.glb` (`0x46546C67` v2) and `.gltf` (+ external `.bin`, base64 `data:` URIs,
  interleaved `byteStride` bufferViews, `TRIANGLE_STRIP`/`TRIANGLE_FAN`, recursive node `matrix`
  and quaternion `(x, y, z, w)` TRS transforms, exact IEC 61966-2-1 sRGB `baseColorTexture`
  decoding, strictly linear `normalTexture` and `[AO, Roughness, Metallic]` `orm_map`, and
  `KHR_materials_transmission` / `KHR_materials_ior`) into `list[tuple[Mesh, Tensor, PBRMaterial]]`.
- `write_glb(path, instances)`:
  Serializes `(Mesh, model, PBRMaterial)` scene instances (including embedded PNG textures and
  PBR extensions) to a standards-compliant binary glTF 2.0 `.glb`.
- `parse_rgbe_hdr(path, device=None)`, `write_rgbe_hdr(path, hdr_chw)`, and
  `load_hdr_environment(path, device=None) -> EnvironmentIBL`:
  Decodes/encodes Radiance RGBE `.hdr` images (adaptive per-channel RLE, raw RGBE, and legacy RLE)
  and pre-convolves Split-Sum `EnvironmentIBL` diffuse irradiance, 5-mip GGX specular pyramid,
  and BRDF LUT.
"""

from __future__ import annotations

import base64
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import struct
from typing import Any, Sequence
import urllib.parse

import numpy as np
from PIL import Image
import torch
from torch import Tensor
import torch.nn.functional as F

from .device import default_device
from .math3d import normalize
from .pbr import EnvironmentIBL, PBRMaterial, compute_tangents
from .resources import Mesh, Texture2D, linear_to_srgb, srgb_to_linear

__all__ = [
    "load_gltf",
    "load_glb",
    "write_glb",
    "parse_rgbe_hdr",
    "write_rgbe_hdr",
    "load_hdr_environment",
]

_GLB_MAGIC = 0x46546C67       # b"glTF"
_GLB_CHUNK_JSON = 0x4E4F534A  # b"JSON"
_GLB_CHUNK_BIN = 0x004E4942   # b"BIN\x00"

# glTF 2.0 accessor componentType -> (numpy little-endian dtype, byte size, norm divisor, is_signed)
_COMPONENT_SPECS: dict[int, tuple[np.dtype[Any], int, float, bool]] = {
    5120: (np.dtype("<i1"), 1, 127.0, True),
    5121: (np.dtype("<u1"), 1, 255.0, False),
    5122: (np.dtype("<i2"), 2, 32767.0, True),
    5123: (np.dtype("<u2"), 2, 65535.0, False),
    5125: (np.dtype("<u4"), 4, 4294967295.0, False),
    5126: (np.dtype("<f4"), 4, 1.0, True),
}

_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


# ---------------------------------------------------------------------------
# 1. glTF 2.0 Binary / JSON Parsing Helpers
# ---------------------------------------------------------------------------


def _decode_data_uri(uri: str) -> bytes:
    """Decode a `data:[<mediatype>][;base64],<data>` URI into raw bytes."""
    comma = uri.find(",")
    if comma < 0:
        raise ValueError(f"Malformed data URI (missing comma): {uri[:48]!r}")
    meta = uri[:comma]
    payload = uri[comma + 1 :]
    if ";base64" in meta:
        return base64.b64decode(payload)
    return urllib.parse.unquote_to_bytes(payload)


def _parse_gltf_container(path: Path) -> tuple[dict[str, Any], list[bytes], Path]:
    """Read `.glb` or `.gltf` from disk, returning `(gltf_dict, buffers_bytes, base_dir)`."""
    raw = path.read_bytes()
    base_dir = path.parent
    glb_bin_chunk: bytes | None = None

    if len(raw) >= 12 and struct.unpack_from("<I", raw, 0)[0] == _GLB_MAGIC:
        magic, version, total_len = struct.unpack_from("<III", raw, 0)
        if version != 2:
            raise ValueError(f"Unsupported GLB version {version} in {path}; expected glTF 2.0")
        limit = min(int(total_len), len(raw))
        offset = 12
        json_bytes: bytes | None = None
        while offset + 8 <= limit:
            chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
            offset += 8
            chunk_data = raw[offset : offset + chunk_len]
            offset += chunk_len
            if chunk_type == _GLB_CHUNK_JSON and json_bytes is None:
                json_bytes = chunk_data
            elif chunk_type == _GLB_CHUNK_BIN and glb_bin_chunk is None:
                glb_bin_chunk = chunk_data
        if json_bytes is None:
            raise ValueError(f"Invalid GLB file {path}: missing JSON chunk")
        gltf = json.loads(json_bytes.decode("utf-8"))
    else:
        gltf = json.loads(raw.decode("utf-8"))

    buffers: list[bytes] = []
    for idx, buf_def in enumerate(gltf.get("buffers", [])):
        uri = buf_def.get("uri")
        if uri is None:
            if idx == 0 and glb_bin_chunk is not None:
                buffers.append(glb_bin_chunk)
            else:
                raise ValueError(f"Buffer {idx} in {path} has no URI and no GLB BIN chunk")
        elif uri.startswith("data:"):
            buffers.append(_decode_data_uri(uri))
        else:
            rel_path = base_dir / urllib.parse.unquote(uri)
            buffers.append(rel_path.read_bytes())

    return gltf, buffers, base_dir


def _read_accessor_numpy(gltf: dict[str, Any], buffers: list[bytes], acc_idx: int) -> np.ndarray:
    """Decode a glTF 2.0 accessor (including strided & sparse views) into a contiguous NumPy array."""
    acc = gltf["accessors"][acc_idx]
    comp_type = int(acc["componentType"])
    if comp_type not in _COMPONENT_SPECS:
        raise ValueError(f"Unsupported glTF accessor componentType {comp_type}")
    dt, comp_size, norm_div, is_signed = _COMPONENT_SPECS[comp_type]

    acc_type = str(acc["type"])
    if acc_type not in _TYPE_COUNTS:
        raise ValueError(f"Unsupported glTF accessor type {acc_type!r}")
    num_comp = _TYPE_COUNTS[acc_type]
    count = int(acc["count"])
    elem_bytes = num_comp * comp_size

    if count == 0:
        arr = np.empty((0, num_comp) if num_comp > 1 else (0,), dtype=dt)
    elif "bufferView" in acc:
        bv = gltf["bufferViews"][int(acc["bufferView"])]
        buf = buffers[int(bv["buffer"])]
        bv_offset = int(bv.get("byteOffset", 0))
        acc_offset = int(acc.get("byteOffset", 0))
        start = bv_offset + acc_offset
        stride = int(bv.get("byteStride", elem_bytes))
        if stride < elem_bytes:
            raise ValueError(f"Invalid bufferView byteStride {stride} < element size {elem_bytes}")

        needed = (count - 1) * stride + elem_bytes
        if start < 0 or start + needed > len(buf):
            raise ValueError(
                f"Accessor {acc_idx} range [{start}, {start + needed}) exceeds buffer size {len(buf)}"
            )

        if stride == elem_bytes:
            arr = np.frombuffer(buf, dtype=dt, count=count * num_comp, offset=start).copy()
            arr = arr.reshape((count, num_comp) if num_comp > 1 else (count,))
        else:
            view = memoryview(buf)[start : start + needed]
            strided = np.ndarray(
                shape=(count, num_comp),
                dtype=dt,
                buffer=view,
                strides=(stride, comp_size),
            )
            arr = strided.copy()
            if num_comp == 1:
                arr = arr.reshape(count)
    else:
        arr = np.zeros((count, num_comp) if num_comp > 1 else (count,), dtype=dt)

    # Apply glTF 2.0 sparse accessor overrides if present
    sparse = acc.get("sparse")
    if sparse is not None:
        s_count = int(sparse["count"])
        if s_count > 0:
            idx_info = sparse["indices"]
            idx_dt, idx_sz, _, _ = _COMPONENT_SPECS[int(idx_info["componentType"])]
            idx_bv = gltf["bufferViews"][int(idx_info["bufferView"])]
            idx_start = int(idx_bv.get("byteOffset", 0)) + int(idx_info.get("byteOffset", 0))
            s_indices = np.frombuffer(
                buffers[int(idx_bv["buffer"])], dtype=idx_dt, count=s_count, offset=idx_start
            ).astype(np.int64)

            val_info = sparse["values"]
            val_bv = gltf["bufferViews"][int(val_info["bufferView"])]
            val_start = int(val_bv.get("byteOffset", 0)) + int(val_info.get("byteOffset", 0))
            val_stride = int(val_bv.get("byteStride", elem_bytes))
            val_buf = buffers[int(val_bv["buffer"])]
            if val_stride == elem_bytes:
                s_vals = np.frombuffer(
                    val_buf, dtype=dt, count=s_count * num_comp, offset=val_start
                ).reshape((s_count, num_comp) if num_comp > 1 else (s_count,))
            else:
                v_needed = (s_count - 1) * val_stride + elem_bytes
                s_vals = np.ndarray(
                    shape=(s_count, num_comp),
                    dtype=dt,
                    buffer=memoryview(val_buf)[val_start : val_start + v_needed],
                    strides=(val_stride, comp_size),
                )
                if num_comp == 1:
                    s_vals = s_vals.reshape(s_count)
            arr[s_indices] = s_vals

    if bool(acc.get("normalized", False)) and comp_type != 5126:
        arr_f = arr.astype(np.float32) / float(norm_div)
        if is_signed:
            arr_f = np.maximum(arr_f, -1.0)
        return arr_f

    return arr


def _decode_image_rgba_float(
    gltf: dict[str, Any],
    buffers: list[bytes],
    base_dir: Path,
    image_idx: int,
) -> Tensor:
    """Decode a glTF `images[image_idx]` entry into a CPU `(4, H, W)` float32 tensor in `[0, 1]`."""
    img_def = gltf["images"][image_idx]
    if "bufferView" in img_def:
        bv = gltf["bufferViews"][int(img_def["bufferView"])]
        buf = buffers[int(bv["buffer"])]
        start = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        pil = Image.open(io.BytesIO(buf[start : start + length])).convert("RGBA")
    elif "uri" in img_def:
        uri = str(img_def["uri"])
        if uri.startswith("data:"):
            pil = Image.open(io.BytesIO(_decode_data_uri(uri))).convert("RGBA")
        else:
            pil = Image.open(base_dir / urllib.parse.unquote(uri)).convert("RGBA")
    else:
        raise ValueError(f"glTF image {image_idx} defines neither 'bufferView' nor 'uri'")

    arr = np.asarray(pil, dtype=np.float32) * (1.0 / 255.0)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _quat_xyzw_to_rot3(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert glTF unit quaternion `(x, y, z, w)` to a right-handed `(3, 3)` rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    inv_n = 1.0 / n
    x, y, z, w = qx * inv_n, qy * inv_n, qz * inv_n, qw * inv_n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    """Compute a glTF node's row-major `(4, 4)` float64 local matrix (`v' = M @ v`)."""
    if "matrix" in node:
        # glTF 2.0 stores 16 matrix elements in column-major order
        m_col = np.asarray(node["matrix"], dtype=np.float64)
        if m_col.size != 16:
            raise ValueError(f"Expected 16 elements in node matrix, got {m_col.size}")
        return m_col.reshape(4, 4).T.copy()

    t = node.get("translation", (0.0, 0.0, 0.0))
    r = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    s = node.get("scale", (1.0, 1.0, 1.0))

    rot3 = _quat_xyzw_to_rot3(float(r[0]), float(r[1]), float(r[2]), float(r[3]))
    scale_vec = np.array([float(s[0]), float(s[1]), float(s[2])], dtype=np.float64)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot3 * scale_vec[None, :]
    mat[0, 3] = float(t[0])
    mat[1, 3] = float(t[1])
    mat[2, 3] = float(t[2])
    return mat


def _triangulate_indices(raw_idx: np.ndarray, mode: int) -> np.ndarray | None:
    """Convert glTF primitive index list under `mode` (`4`=TRIANGLES, `5`=STRIP, `6`=FAN) to `(F, 3)`."""
    flat = raw_idx.reshape(-1).astype(np.int64)
    n = int(flat.shape[0])
    if mode == 4:  # TRIANGLES
        f_cnt = n // 3
        if f_cnt == 0:
            return None
        return flat[: f_cnt * 3].reshape(f_cnt, 3)
    if mode == 5:  # TRIANGLE_STRIP
        if n < 3:
            return None
        tris = np.empty((n - 2, 3), dtype=np.int64)
        even = np.arange(0, n - 2, 2)
        odd = np.arange(1, n - 2, 2)
        if even.size > 0:
            tris[even, 0] = flat[even]
            tris[even, 1] = flat[even + 1]
            tris[even, 2] = flat[even + 2]
        if odd.size > 0:
            tris[odd, 0] = flat[odd + 1]
            tris[odd, 1] = flat[odd]
            tris[odd, 2] = flat[odd + 2]
        return tris
    if mode == 6:  # TRIANGLE_FAN
        if n < 3:
            return None
        i = np.arange(1, n - 1)
        return np.stack([np.full_like(i, flat[0]), flat[i], flat[i + 1]], axis=-1)
    # Modes 0..3 are points/lines (non-surface primitives)
    return None


def _build_pbr_material(
    gltf: dict[str, Any],
    buffers: list[bytes],
    base_dir: Path,
    mat_idx: int | None,
    dev: torch.device,
    raw_img_cache: dict[int, Tensor],
    tex_cache: dict[tuple[str, Any], Texture2D],
) -> PBRMaterial:
    """Convert a glTF 2.0 material definition into a `PBRMaterial` on `dev`."""
    if mat_idx is None:
        return PBRMaterial()

    materials = gltf.get("materials", [])
    if mat_idx < 0 or mat_idx >= len(materials):
        return PBRMaterial()
    mat_def = materials[mat_idx]
    textures_list = gltf.get("textures", [])

    def _get_raw_rgba(tex_info: dict[str, Any] | None) -> tuple[int, Tensor] | None:
        if tex_info is None:
            return None
        t_idx = int(tex_info["index"])
        if t_idx < 0 or t_idx >= len(textures_list):
            return None
        src_val = textures_list[t_idx].get("source")
        if src_val is None:
            return None
        img_idx = int(src_val)
        if img_idx not in raw_img_cache:
            raw_img_cache[img_idx] = _decode_image_rgba_float(gltf, buffers, base_dir, img_idx)
        return img_idx, raw_img_cache[img_idx]

    pbr = mat_def.get("pbrMetallicRoughness", {})
    base_factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
    albedo = (float(base_factor[0]), float(base_factor[1]), float(base_factor[2]))
    metallic = float(pbr.get("metallicFactor", 1.0))
    roughness = float(pbr.get("roughnessFactor", 1.0))

    uv_scale = (1.0, 1.0)
    base_tex_info = pbr.get("baseColorTexture")
    if isinstance(base_tex_info, dict):
        tt = base_tex_info.get("extensions", {}).get("KHR_texture_transform")
        if isinstance(tt, dict) and "scale" in tt:
            sc = tt["scale"]
            uv_scale = (float(sc[0]), float(sc[1]))

    # 1. Albedo Texture (IEC 61966-2-1 piecewise sRGB -> linear RGB!)
    albedo_map: Texture2D | None = None
    base_raw = _get_raw_rgba(base_tex_info)
    if base_raw is not None:
        b_id, b_rgba = base_raw
        key_a = ("srgb_rgb", b_id)
        if key_a not in tex_cache:
            lin_rgb = srgb_to_linear(b_rgba[:3]).to(dev).contiguous()
            tex_cache[key_a] = Texture2D(lin_rgb, trainable=False)
        albedo_map = tex_cache[key_a]

    # 2. Normal Texture (strictly linear tangent-space RGB + normalTexture.scale)
    normal_map: Texture2D | None = None
    normal_scale = 1.0
    norm_tex_info = mat_def.get("normalTexture")
    if isinstance(norm_tex_info, dict):
        normal_scale = float(norm_tex_info.get("scale", 1.0))
        norm_raw = _get_raw_rgba(norm_tex_info)
        if norm_raw is not None:
            n_id, n_rgba = norm_raw
            key_n = ("linear_rgb", n_id)
            if key_n not in tex_cache:
                tex_cache[key_n] = Texture2D(n_rgba[:3].to(dev).contiguous(), trainable=False)
            normal_map = tex_cache[key_n]

    # 3. ORM Texture (strictly linear: ch0 = Occlusion R, ch1 = Roughness G, ch2 = Metallic B)
    orm_map: Texture2D | None = None
    mr_raw = _get_raw_rgba(pbr.get("metallicRoughnessTexture"))
    occ_tex_info = mat_def.get("occlusionTexture")
    occ_raw = _get_raw_rgba(occ_tex_info) if isinstance(occ_tex_info, dict) else None
    occ_strength = float(occ_tex_info.get("strength", 1.0)) if isinstance(occ_tex_info, dict) else 1.0

    if mr_raw is not None or occ_raw is not None:
        mr_id = mr_raw[0] if mr_raw is not None else -1
        occ_id = occ_raw[0] if occ_raw is not None else -1
        key_orm = ("orm", mr_id, occ_id, round(occ_strength, 5))
        if key_orm not in tex_cache:
            if mr_raw is not None:
                mr_rgba = mr_raw[1]
                h_t, w_t = int(mr_rgba.shape[1]), int(mr_rgba.shape[2])
                rough_ch = mr_rgba[1]
                metal_ch = mr_rgba[2]
            else:
                assert occ_raw is not None
                h_t, w_t = int(occ_raw[1].shape[1]), int(occ_raw[1].shape[2])
                rough_ch = torch.ones((h_t, w_t), dtype=torch.float32)
                metal_ch = torch.ones((h_t, w_t), dtype=torch.float32)

            if occ_raw is not None:
                occ_r = occ_raw[1][0]
                if int(occ_r.shape[0]) != h_t or int(occ_r.shape[1]) != w_t:
                    occ_r = F.interpolate(
                        occ_r.view(1, 1, occ_r.shape[0], occ_r.shape[1]),
                        size=(h_t, w_t),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0).squeeze(0)
                ao_ch = (1.0 + occ_strength * (occ_r - 1.0)).clamp(0.0, 1.0)
            else:
                ao_ch = torch.ones((h_t, w_t), dtype=torch.float32)

            orm_tensor = torch.stack([ao_ch, rough_ch, metal_ch], dim=0).to(dev).contiguous()
            tex_cache[key_orm] = Texture2D(orm_tensor, trainable=False)
        orm_map = tex_cache[key_orm]

    # 4. Emissive + Dielectric Transmission / IOR / Volume extensions
    em_fac = mat_def.get("emissiveFactor", [0.0, 0.0, 0.0])
    exts = mat_def.get("extensions", {})
    em_strength = float(exts.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0))
    if "emissiveTexture" in mat_def:
        # glTF multiplies emissiveFactor (typically [1, 1, 1]) by emissiveTexture, which is usually
        # mostly black with small glowing accents. Since PBRMaterial uses uniform scalar emission,
        # avoid flooding the whole surface with emissiveFactor when an emissiveTexture is present.
        em_raw = _get_raw_rgba(mat_def.get("emissiveTexture"))
        if em_raw is not None:
            em_lin = srgb_to_linear(em_raw[1][:3])
            em_mean = em_lin.mean(dim=(1, 2))
            if float(em_mean.max().item()) < 0.08:
                emission = (0.0, 0.0, 0.0)
            else:
                emission = (
                    float(em_fac[0]) * float(em_mean[0].item()) * em_strength,
                    float(em_fac[1]) * float(em_mean[1].item()) * em_strength,
                    float(em_fac[2]) * float(em_mean[2].item()) * em_strength,
                )
        else:
            emission = (0.0, 0.0, 0.0)
    else:
        emission = (
            float(em_fac[0]) * em_strength,
            float(em_fac[1]) * em_strength,
            float(em_fac[2]) * em_strength,
        )

    transmission = float(exts.get("KHR_materials_transmission", {}).get("transmissionFactor", 0.0))
    ior = float(exts.get("KHR_materials_ior", {}).get("ior", 1.5))
    att_col = exts.get("KHR_materials_volume", {}).get("attenuationColor", [0.92, 0.98, 1.0])
    absorption_color = (float(att_col[0]), float(att_col[1]), float(att_col[2]))

    return PBRMaterial(
        albedo=albedo,
        metallic=metallic,
        roughness=roughness,
        ior=ior,
        transmission=transmission,
        absorption_color=absorption_color,
        emission=emission,
        normal_scale=normal_scale,
        uv_scale=uv_scale,
        albedo_map=albedo_map,
        normal_map=normal_map,
        orm_map=orm_map,
    )


def _decode_primitive(
    gltf: dict[str, Any],
    buffers: list[bytes],
    base_dir: Path,
    prim: dict[str, Any],
    dev: torch.device,
    raw_img_cache: dict[int, Tensor],
    tex_cache: dict[tuple[str, Any], Texture2D],
) -> tuple[Mesh, PBRMaterial] | None:
    """Decode a single glTF mesh primitive into `(Mesh, PBRMaterial)` on `dev`."""
    attrs = prim.get("attributes", {})
    if "POSITION" not in attrs:
        return None
    mode = int(prim.get("mode", 4))

    pos_np = _read_accessor_numpy(gltf, buffers, int(attrs["POSITION"])).astype(np.float32)
    if pos_np.ndim != 2 or pos_np.shape[1] < 3 or pos_np.shape[0] == 0:
        return None
    v_cnt = int(pos_np.shape[0])

    if "indices" in prim:
        raw_idx = _read_accessor_numpy(gltf, buffers, int(prim["indices"]))
    else:
        raw_idx = np.arange(v_cnt, dtype=np.int64)
    faces_np = _triangulate_indices(raw_idx, mode)
    if faces_np is None or faces_np.shape[0] == 0:
        return None

    vertices = torch.from_numpy(np.ascontiguousarray(pos_np[:, :3])).to(dev)
    faces = torch.from_numpy(np.ascontiguousarray(faces_np)).to(device=dev, dtype=torch.int64)

    if "TEXCOORD_0" in attrs:
        uv_np = _read_accessor_numpy(gltf, buffers, int(attrs["TEXCOORD_0"])).astype(np.float32).copy()
        # glTF UV origin is top-left (v=0 top row); TorchGFX `sample2d` has v=1 top row, v=0 bottom row
        uv_np[:, 1] = 1.0 - uv_np[:, 1]
        uvs = torch.from_numpy(np.ascontiguousarray(uv_np[:, :2])).to(dev)
    else:
        uvs = torch.zeros((v_cnt, 2), dtype=torch.float32, device=dev)

    colors: Tensor | None = None
    if "COLOR_0" in attrs:
        col_np = _read_accessor_numpy(gltf, buffers, int(attrs["COLOR_0"])).astype(np.float32)
        if col_np.ndim == 2 and col_np.shape[1] >= 3:
            colors = torch.from_numpy(np.ascontiguousarray(col_np[:, :3])).to(dev)

    if "NORMAL" in attrs:
        norm_np = _read_accessor_numpy(gltf, buffers, int(attrs["NORMAL"])).astype(np.float32)
        normals = normalize(torch.from_numpy(np.ascontiguousarray(norm_np[:, :3])).to(dev))
        mesh = Mesh(vertices=vertices, faces=faces, normals=normals, uvs=uvs, colors=colors)
    else:
        dummy_normals = torch.zeros_like(vertices)
        mesh = Mesh(vertices=vertices, faces=faces, normals=dummy_normals, uvs=uvs, colors=colors).recompute_normals()

    mat_idx = int(prim["material"]) if "material" in prim else None
    material = _build_pbr_material(gltf, buffers, base_dir, mat_idx, dev, raw_img_cache, tex_cache)
    return mesh, material


# ---------------------------------------------------------------------------
# 2. Public glTF 2.0 Scene Import & Binary `.glb` Export
# ---------------------------------------------------------------------------


def load_gltf(
    path: str | Path,
    device: torch.device | str | None = None,
) -> list[tuple[Mesh, Tensor, PBRMaterial]]:
    """Load a glTF 2.0 `.glb` or `.gltf` scene into `(Mesh, world_model_4x4, PBRMaterial)` tuples.

    Args:
        path: Path to a `.glb` or `.gltf` asset file.
        device: Target PyTorch device (`cpu`, `mps`, `cuda`). Defaults to `default_device()`.

    Returns:
        Ordered list of `(mesh, model_matrix, pbr_material)` scene draw instances.
    """
    dev = default_device(device)
    gltf, buffers, base_dir = _parse_gltf_container(Path(path))

    nodes = gltf.get("nodes", [])
    meshes_list = gltf.get("meshes", [])
    scenes = gltf.get("scenes", [])

    if scenes:
        scene_idx = int(gltf.get("scene", 0))
        scene_idx = max(0, min(scene_idx, len(scenes) - 1))
        root_indices = [int(i) for i in scenes[scene_idx].get("nodes", [])]
    elif nodes:
        child_set: set[int] = set()
        for nd in nodes:
            for ch in nd.get("children", []):
                child_set.add(int(ch))
        root_indices = [i for i in range(len(nodes)) if i not in child_set]
    else:
        root_indices = []

    raw_img_cache: dict[int, Tensor] = {}
    tex_cache: dict[tuple[str, Any], Texture2D] = {}
    prim_cache: dict[tuple[int, int], tuple[Mesh, PBRMaterial] | None] = {}
    instances: list[tuple[Mesh, Tensor, PBRMaterial]] = []

    def _traverse(node_idx: int, parent_mat: np.ndarray, ancestors: frozenset[int]) -> None:
        if node_idx < 0 or node_idx >= len(nodes) or node_idx in ancestors:
            return
        node = nodes[node_idx]
        world_mat = parent_mat @ _node_local_matrix(node)

        if "mesh" in node:
            m_idx = int(node["mesh"])
            if 0 <= m_idx < len(meshes_list):
                model_t = torch.from_numpy(world_mat.astype(np.float32)).to(dev).contiguous()
                for p_idx, prim in enumerate(meshes_list[m_idx].get("primitives", [])):
                    pkey = (m_idx, p_idx)
                    if pkey not in prim_cache:
                        prim_cache[pkey] = _decode_primitive(
                            gltf, buffers, base_dir, prim, dev, raw_img_cache, tex_cache
                        )
                    decoded = prim_cache[pkey]
                    if decoded is not None:
                        instances.append((decoded[0], model_t.clone(), decoded[1]))

        next_anc = ancestors | {node_idx}
        for child_idx in node.get("children", []):
            _traverse(int(child_idx), world_mat, next_anc)

    ident = np.eye(4, dtype=np.float64)
    for r_idx in root_indices:
        _traverse(r_idx, ident, frozenset())

    # Fallback for standalone mesh-only glTF files without scene/node definitions
    if not instances and not nodes and meshes_list:
        ident_t = torch.eye(4, dtype=torch.float32, device=dev)
        for m_idx, m_def in enumerate(meshes_list):
            for p_idx, prim in enumerate(m_def.get("primitives", [])):
                decoded = _decode_primitive(gltf, buffers, base_dir, prim, dev, raw_img_cache, tex_cache)
                if decoded is not None:
                    instances.append((decoded[0], ident_t.clone(), decoded[1]))

    return instances


def load_glb(
    path: str | Path,
    device: torch.device | str | None = None,
) -> list[tuple[Mesh, Tensor, PBRMaterial]]:
    """Alias for `load_gltf` supporting both binary `.glb` and JSON `.gltf` assets."""
    return load_gltf(path, device=device)


def _vec3_tuple(v: Sequence[float] | Tensor) -> list[float]:
    if isinstance(v, Tensor):
        flat = v.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        return [float(flat[0].item()), float(flat[1].item()), float(flat[2].item())]
    return [float(v[0]), float(v[1]), float(v[2])]


def _scalar_float(v: float | Tensor) -> float:
    if isinstance(v, Tensor):
        return float(v.detach().to(device="cpu", dtype=torch.float32).reshape(-1)[0].item())
    return float(v)


def _encode_texture_png_bytes(tex: Texture2D, convert_linear_to_srgb: bool) -> bytes:
    """Encode a `Texture2D` `(C, H, W)` tensor as 8-bit PNG bytes (applying exact sRGB OETF if requested)."""
    data = tex.data.detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)
    c, h, w = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])
    if c == 1:
        rgb = data.expand(3, h, w)
        alpha: Tensor | None = None
    elif c >= 4:
        rgb = data[:3]
        alpha = data[3:4]
    else:
        rgb = data[:3]
        alpha = None

    if convert_linear_to_srgb:
        rgb = linear_to_srgb(rgb).clamp(0.0, 1.0)

    if alpha is not None:
        chw = torch.cat([rgb, alpha], dim=0)
        mode = "RGBA"
    else:
        chw = rgb
        mode = "RGB"

    hwc_u8 = (chw.permute(1, 2, 0).numpy() * 255.0 + 0.5).clip(0.0, 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(hwc_u8, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def write_glb(
    path: str | Path,
    instances: Sequence[tuple[Mesh, Tensor | None, PBRMaterial]],
) -> Path:
    """Serialize `(Mesh, model_4x4, PBRMaterial)` instances into a binary glTF 2.0 `.glb` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bin_chunks: list[bytes] = []
    bin_offset = 0
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    extensions_used: set[str] = set()
    tex_dedup: dict[tuple[int, bool], int] = {}

    def _append_buffer_view(raw_bytes: bytes, target: int | None = None) -> int:
        nonlocal bin_offset
        pad = (4 - (bin_offset % 4)) % 4
        if pad:
            bin_chunks.append(b"\x00" * pad)
            bin_offset += pad
        bv_idx = len(buffer_views)
        bv_entry: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": bin_offset,
            "byteLength": len(raw_bytes),
        }
        if target is not None:
            bv_entry["target"] = target
        buffer_views.append(bv_entry)
        bin_chunks.append(raw_bytes)
        bin_offset += len(raw_bytes)
        return bv_idx

    def _register_texture(tex: Texture2D, is_srgb: bool) -> int:
        key = (id(tex.data), is_srgb)
        if key in tex_dedup:
            return tex_dedup[key]
        png_bytes = _encode_texture_png_bytes(tex, convert_linear_to_srgb=is_srgb)
        bv_idx = _append_buffer_view(png_bytes)
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        tex_idx = len(textures)
        textures.append({"source": img_idx})
        tex_dedup[key] = tex_idx
        return tex_idx

    for idx, (mesh, model, mat) in enumerate(instances):
        pos_np = mesh.vertices.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        norm_np = normalize(mesh.normals.detach().to(device="cpu", dtype=torch.float32)).contiguous().numpy()
        uv_np = mesh.uvs.detach().to(device="cpu", dtype=torch.float32).clone().numpy()
        uv_np[:, 1] = 1.0 - uv_np[:, 1]  # TorchGFX bottom-left UV -> glTF top-left UV
        uv_np = np.ascontiguousarray(uv_np)

        faces_i64 = mesh.faces.detach().to(device="cpu", dtype=torch.int64).reshape(-1).numpy()
        v_cnt = int(pos_np.shape[0])
        if v_cnt <= 65535 and (faces_i64.size == 0 or int(faces_i64.max()) <= 65535):
            idx_np = faces_i64.astype("<u2")
            idx_comp_type = 5123
        else:
            idx_np = faces_i64.astype("<u4")
            idx_comp_type = 5125

        pos_bv = _append_buffer_view(pos_np.astype("<f4").tobytes(), target=34962)
        pos_acc = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": v_cnt,
                "type": "VEC3",
                "min": pos_np.min(axis=0).astype(float).tolist(),
                "max": pos_np.max(axis=0).astype(float).tolist(),
            }
        )

        norm_bv = _append_buffer_view(norm_np.astype("<f4").tobytes(), target=34962)
        norm_acc = len(accessors)
        accessors.append(
            {
                "bufferView": norm_bv,
                "componentType": 5126,
                "count": v_cnt,
                "type": "VEC3",
            }
        )

        uv_bv = _append_buffer_view(uv_np.astype("<f4").tobytes(), target=34962)
        uv_acc = len(accessors)
        accessors.append(
            {
                "bufferView": uv_bv,
                "componentType": 5126,
                "count": v_cnt,
                "type": "VEC2",
            }
        )

        prim_attrs: dict[str, int] = {
            "POSITION": pos_acc,
            "NORMAL": norm_acc,
            "TEXCOORD_0": uv_acc,
        }
        if mat.normal_map is not None:
            # The UV conversion reverses V. Preserve the frame in which the normal map was baked.
            tangents = compute_tangents(mesh).detach().cpu().numpy().astype("<f4")
            tangent_bv = _append_buffer_view(tangents.tobytes(), target=34962)
            prim_attrs["TANGENT"] = len(accessors)
            accessors.append({"bufferView": tangent_bv, "componentType": 5126, "count": v_cnt, "type": "VEC4"})
        if mesh.colors is not None:
            col_np = mesh.colors.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()[:, :3]
            col_bv = _append_buffer_view(col_np.astype("<f4").tobytes(), target=34962)
            col_acc = len(accessors)
            accessors.append(
                {
                    "bufferView": col_bv,
                    "componentType": 5126,
                    "count": v_cnt,
                    "type": "VEC3",
                }
            )
            prim_attrs["COLOR_0"] = col_acc

        idx_bv = _append_buffer_view(idx_np.tobytes(), target=34963)
        idx_acc = len(accessors)
        accessors.append(
            {
                "bufferView": idx_bv,
                "componentType": idx_comp_type,
                "count": int(idx_np.size),
                "type": "SCALAR",
            }
        )

        # Material entry
        albedo_rgb = _vec3_tuple(mat.albedo)
        pbr_dict: dict[str, Any] = {
            "baseColorFactor": [albedo_rgb[0], albedo_rgb[1], albedo_rgb[2], 1.0],
            "metallicFactor": _scalar_float(mat.metallic),
            "roughnessFactor": _scalar_float(mat.roughness),
        }
        if mat.albedo_map is not None:
            base_tex_entry: dict[str, Any] = {"index": _register_texture(mat.albedo_map, is_srgb=True)}
            if tuple(mat.uv_scale) != (1.0, 1.0):
                extensions_used.add("KHR_texture_transform")
                base_tex_entry["extensions"] = {
                    "KHR_texture_transform": {"scale": [float(mat.uv_scale[0]), float(mat.uv_scale[1])]}
                }
            pbr_dict["baseColorTexture"] = base_tex_entry

        mat_dict: dict[str, Any] = {"pbrMetallicRoughness": pbr_dict}
        if mat.normal_map is not None:
            mat_dict["normalTexture"] = {
                "index": _register_texture(mat.normal_map, is_srgb=False),
                "scale": float(mat.normal_scale),
            }
        if mat.orm_map is not None:
            orm_tex_idx = _register_texture(mat.orm_map, is_srgb=False)
            pbr_dict["metallicRoughnessTexture"] = {"index": orm_tex_idx}
            mat_dict["occlusionTexture"] = {"index": orm_tex_idx, "strength": 1.0}

        em_rgb = _vec3_tuple(mat.emission)
        max_em = max(em_rgb)
        if max_em > 1.0:
            extensions_used.add("KHR_materials_emissive_strength")
            mat_dict["emissiveFactor"] = [c / max_em for c in em_rgb]
            mat_dict.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
                "emissiveStrength": float(max_em)
            }
        elif any(c > 0.0 for c in em_rgb):
            mat_dict["emissiveFactor"] = em_rgb

        if float(mat.transmission) > 0.0:
            extensions_used.add("KHR_materials_transmission")
            mat_dict.setdefault("extensions", {})["KHR_materials_transmission"] = {
                "transmissionFactor": float(mat.transmission)
            }
            extensions_used.add("KHR_materials_volume")
            mat_dict.setdefault("extensions", {})["KHR_materials_volume"] = {
                "attenuationColor": _vec3_tuple(mat.absorption_color)
            }
        if abs(float(mat.ior) - 1.5) > 1e-5 or float(mat.transmission) > 0.0:
            extensions_used.add("KHR_materials_ior")
            mat_dict.setdefault("extensions", {})["KHR_materials_ior"] = {"ior": float(mat.ior)}

        mat_idx = len(materials)
        materials.append(mat_dict)

        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": f"mesh_{idx}",
                "primitives": [{"attributes": prim_attrs, "indices": idx_acc, "material": mat_idx, "mode": 4}],
            }
        )

        node_entry: dict[str, Any] = {"name": f"node_{idx}", "mesh": mesh_idx}
        if model is not None:
            m_cpu = model.detach().to(device="cpu", dtype=torch.float32).numpy()
            if not np.allclose(m_cpu, np.eye(4, dtype=np.float32), atol=1e-7):
                # glTF node.matrix is 16 floats in column-major order
                node_entry["matrix"] = m_cpu.T.reshape(-1).astype(float).tolist()
        nodes.append(node_entry)

    bin_pad = (4 - (bin_offset % 4)) % 4
    if bin_pad:
        bin_chunks.append(b"\x00" * bin_pad)
        bin_offset += bin_pad
    bin_blob = b"".join(bin_chunks)

    gltf_root: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "TorchGFX io_gltf"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}] if len(bin_blob) > 0 else [],
    }
    if textures:
        gltf_root["textures"] = textures
        gltf_root["images"] = images
    if extensions_used:
        gltf_root["extensionsUsed"] = sorted(extensions_used)

    json_raw = json.dumps(gltf_root, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_raw) % 4)) % 4
    if json_pad:
        json_raw += b" " * json_pad

    total_len = 12 + 8 + len(json_raw) + (8 + len(bin_blob) if len(bin_blob) > 0 else 0)
    with out_path.open("wb") as fp:
        fp.write(struct.pack("<III", _GLB_MAGIC, 2, total_len))
        fp.write(struct.pack("<II", len(json_raw), _GLB_CHUNK_JSON))
        fp.write(json_raw)
        if len(bin_blob) > 0:
            fp.write(struct.pack("<II", len(bin_blob), _GLB_CHUNK_BIN))
            fp.write(bin_blob)

    return out_path


# ---------------------------------------------------------------------------
# 3. Radiance `.hdr` (RGBE) Reader, Writer & Split-Sum `EnvironmentIBL` Loader
# ---------------------------------------------------------------------------


def parse_rgbe_hdr(
    path: str | Path,
    device: torch.device | str | None = None,
) -> Tensor:
    """Decode a Radiance `.hdr` (`#?RADIANCE` / `#?RGBE`) image into a `(3, H, W)` linear float32 Tensor."""
    dev = default_device(device)
    data = Path(path).read_bytes()
    n_bytes = len(data)
    if n_bytes < 16:
        raise ValueError(f"Radiance HDR file {path} is too short ({n_bytes} bytes)")

    # 1. Parse ASCII header lines up to the empty line separator
    pos = 0
    first_line = True
    while pos < n_bytes:
        nl = data.find(b"\n", pos)
        if nl < 0:
            raise ValueError(f"Invalid Radiance HDR header in {path}: missing newline")
        line = data[pos:nl].rstrip(b"\r").decode("latin-1").strip()
        pos = nl + 1
        if first_line:
            first_line = False
            if line == "":
                break
            continue
        if line == "":
            break

    # 2. Parse resolution / orientation string (e.g. `-Y 512 +X 1024`)
    nl = data.find(b"\n", pos)
    if nl < 0:
        raise ValueError(f"Invalid Radiance HDR file {path}: missing resolution string")
    res_line = data[pos:nl].rstrip(b"\r").decode("latin-1").strip()
    pos = nl + 1
    parts = res_line.split()
    if len(parts) != 4:
        raise ValueError(f"Unsupported Radiance HDR resolution string {res_line!r} in {path}")

    ax0, sz0_s, ax1, sz1_s = parts[0], parts[1], parts[2], parts[3]
    sz0, sz1 = int(sz0_s), int(sz1_s)
    if ax0 in ("-Y", "+Y") and ax1 in ("+X", "-X"):
        height, width = sz0, sz1
        transposed = False
        flip_y = ax0 == "+Y"
        flip_x = ax1 == "-X"
    elif ax0 in ("+X", "-X") and ax1 in ("-Y", "+Y"):
        height, width = sz0, sz1  # scanlines are sz0, pixels per scanline are sz1; transpose after
        transposed = True
        flip_x = ax0 == "-X"
        flip_y = ax1 == "+Y"
    else:
        raise ValueError(f"Unsupported Radiance HDR axis spec {res_line!r} in {path}")

    if height <= 0 or width <= 0:
        raise ValueError(f"Non-positive HDR dimensions ({width}x{height}) in {path}")

    rgbe = np.empty((height, width, 4), dtype=np.uint8)
    mv = memoryview(data)

    # 3. Decode scanlines (adaptive new-style per-channel RLE, raw RGBE, or legacy RLE)
    for y in range(height):
        if pos + 4 > n_bytes:
            raise ValueError(f"Unexpected EOF at scanline {y}/{height} in {path}")

        b0, b1, b2, b3 = data[pos], data[pos + 1], data[pos + 2], data[pos + 3]
        if 8 <= width <= 0x7FFF and b0 == 2 and b1 == 2 and (((b2 << 8) | b3) == width):
            pos += 4
            for ch in range(4):
                col = 0
                chan_row = rgbe[y, :, ch]
                while col < width:
                    if pos >= n_bytes:
                        raise ValueError(f"Unexpected EOF in RLE channel {ch} at row {y} in {path}")
                    code = data[pos]
                    pos += 1
                    if code > 128:
                        run_len = code - 128
                        if pos >= n_bytes or col + run_len > width:
                            raise ValueError(f"Malformed RLE run (len={run_len}, col={col}/{width}) in {path}")
                        chan_row[col : col + run_len] = data[pos]
                        pos += 1
                        col += run_len
                    elif code > 0:
                        if pos + code > n_bytes or col + code > width:
                            raise ValueError(f"Malformed RLE literal (len={code}, col={col}/{width}) in {path}")
                        chan_row[col : col + code] = np.frombuffer(mv[pos : pos + code], dtype=np.uint8)
                        pos += code
                        col += code
                    else:
                        raise ValueError(f"Invalid zero RLE count at row {y} in {path}")
        else:
            # Uncompressed or legacy `[1, 1, 1, count]` RLE scanline
            col = 0
            rshift = 0
            while col < width:
                if pos + 4 > n_bytes:
                    raise ValueError(f"Unexpected EOF in uncompressed scanline {y} in {path}")
                r, g, b, e = data[pos], data[pos + 1], data[pos + 2], data[pos + 3]
                pos += 4
                if r == 1 and g == 1 and b == 1:
                    if col == 0:
                        raise ValueError(f"Legacy RLE repeat without preceding pixel at row {y} in {path}")
                    run_len = e << rshift
                    end_col = min(col + run_len, width)
                    rgbe[y, col:end_col] = rgbe[y, col - 1]
                    col = end_col
                    rshift += 8
                else:
                    rgbe[y, col, 0] = r
                    rgbe[y, col, 1] = g
                    rgbe[y, col, 2] = b
                    rgbe[y, col, 3] = e
                    col += 1
                    rshift = 0

    if flip_y:
        rgbe = rgbe[::-1]
    if flip_x:
        rgbe = rgbe[:, ::-1]
    if transposed:
        rgbe = np.transpose(rgbe, (1, 0, 2))

    # 4. Vectorized RGBE -> linear float32 conversion
    exp = rgbe[..., 3].astype(np.int32)
    nonzero = exp > 0
    scale = np.where(nonzero, np.ldexp(np.float32(1.0), exp - 136), np.float32(0.0)).astype(np.float32)
    hdr_hwc = rgbe[..., :3].astype(np.float32) * scale[..., None]
    hdr_chw = np.ascontiguousarray(np.transpose(hdr_hwc, (2, 0, 1)))
    return torch.from_numpy(hdr_chw).to(device=dev, dtype=torch.float32)


def _encode_rle_channel(chan_row: np.ndarray) -> bytearray:
    """Encode a 1D `uint8` scanline channel with adaptive Radiance RLE."""
    w = int(chan_row.shape[0])
    out = bytearray()
    i = 0
    while i < w:
        # Look for a run of >= 4 identical consecutive bytes
        run_start = i
        while run_start < w:
            run_end = run_start + 1
            val = int(chan_row[run_start])
            while run_end < w and run_end - run_start < 127 and int(chan_row[run_end]) == val:
                run_end += 1
            if run_end - run_start >= 4:
                break
            run_start += 1

        # Emit any preceding non-run literal chunks (up to 128 bytes per packet)
        while i < run_start:
            lit_len = min(run_start - i, 128)
            out.append(lit_len)
            out.extend(chan_row[i : i + lit_len].tobytes())
            i += lit_len

        # Emit the run if found
        if i < w:
            val = int(chan_row[i])
            run_end = i + 1
            while run_end < w and run_end - i < 127 and int(chan_row[run_end]) == val:
                run_end += 1
            run_len = run_end - i
            out.append(128 + run_len)
            out.append(val)
            i = run_end
    return out


def write_rgbe_hdr(path: str | Path, hdr_chw: Tensor) -> Path:
    """Encode a `(3, H, W)` (or `(H, W, 3)`) linear float32 HDR Tensor to a Radiance `.hdr` file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t = hdr_chw.detach().to(device="cpu", dtype=torch.float32)
    if t.ndim != 3:
        raise ValueError(f"Expected 3D HDR tensor, got shape {tuple(t.shape)}")
    if t.shape[0] in (3, 4) and t.shape[-1] not in (3, 4):
        hwc = t[:3].permute(1, 2, 0).clamp(min=0.0).numpy()
    elif t.shape[-1] in (3, 4):
        hwc = t[..., :3].clamp(min=0.0).numpy()
    else:
        raise ValueError(f"Expected (3, H, W) or (H, W, 3) HDR tensor, got shape {tuple(t.shape)}")

    h, w, _ = hwc.shape
    max_c = np.max(hwc, axis=-1)
    active = max_c >= 1e-32
    mant, exp = np.frexp(np.where(active, max_c, 1.0))
    fac = np.where(active, np.ldexp(np.float32(256.0), -exp), np.float32(0.0))

    rgb_q = np.rint(hwc * fac[..., None]).astype(np.int32)
    overflow = np.any(rgb_q >= 256, axis=-1) & active
    if np.any(overflow):
        exp = np.where(overflow, exp + 1, exp)
        rgb_q = np.where(overflow[..., None], (rgb_q + 1) >> 1, rgb_q)

    exp_biased = exp + 128
    under = (~active) | (exp_biased <= 0)
    over_e = exp_biased > 255

    rgbe = np.empty((h, w, 4), dtype=np.uint8)
    rgbe[..., :3] = np.clip(rgb_q, 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.clip(exp_biased, 0, 255).astype(np.uint8)
    rgbe[under] = 0
    rgbe[over_e, :3] = 255
    rgbe[over_e, 3] = 255

    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=1.0\n\n-Y {h} +X {w}\n".encode("ascii")
    body = bytearray(header)
    if 8 <= w <= 0x7FFF:
        scan_hdr = bytes([2, 2, (w >> 8) & 0xFF, w & 0xFF])
        for y in range(h):
            body.extend(scan_hdr)
            for ch in range(4):
                body.extend(_encode_rle_channel(rgbe[y, :, ch]))
    else:
        body.extend(rgbe.tobytes())

    out_path.write_bytes(bytes(body))
    return out_path


def _radical_inverse_vdc(bits: Tensor) -> Tensor:
    b = bits.to(torch.int64)
    b = ((b << 16) | (b >> 16)) & 0xFFFFFFFF
    b = (((b & 0x55555555) << 1) | ((b & 0xAAAAAAAA) >> 1)) & 0xFFFFFFFF
    b = (((b & 0x33333333) << 2) | ((b & 0xCCCCCCCC) >> 2)) & 0xFFFFFFFF
    b = (((b & 0x0F0F0F0F) << 4) | ((b & 0xF0F0F0F0) >> 4)) & 0xFFFFFFFF
    b = (((b & 0x00FF00FF) << 8) | ((b & 0xFF00FF00) >> 8)) & 0xFFFFFFFF
    return b.to(torch.float32) * 2.3283064365386963e-10


def _hammersley_2d(num_samples: int, device: torch.device) -> Tensor:
    idx = torch.arange(num_samples, dtype=torch.int64, device=device)
    u1 = (idx.to(torch.float32) + 0.5) / float(num_samples)
    u2 = _radical_inverse_vdc(idx)
    return torch.stack([u1, u2], dim=-1)


def _equirect_dirs(height: int, width: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Equirectangular `(H, W, 3)` directions matching `u = atan2(z, x)/(2*pi) + 0.5, v = acos(y)/pi`."""
    u = (torch.arange(width, dtype=torch.float32, device=device) + 0.5) / float(width)
    v = (torch.arange(height, dtype=torch.float32, device=device) + 0.5) / float(height)
    gv, gu = torch.meshgrid(v, u, indexing="ij")
    phi = (gu - 0.5) * (2.0 * math.pi)
    theta = gv * math.pi
    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)
    dirs = torch.stack([sin_t * torch.cos(phi), cos_t, sin_t * torch.sin(phi)], dim=-1)
    return dirs, sin_t


@lru_cache(maxsize=2)
def _cached_hdr_ibl_tables_cpu(n_samples: int = 32) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Precompute CPU spherical quadrature, GGX sample grids, and Split-Sum BRDF LUT."""
    cpu = torch.device("cpu")
    irr_dirs, irr_sin = _equirect_dirs(32, 64, cpu)
    d_omega = (2.0 * math.pi / 64.0) * (math.pi / 32.0) * irr_sin.reshape(1, -1)
    cos_mat = (irr_dirs.reshape(-1, 3) @ irr_dirs.reshape(-1, 3).transpose(0, 1)).clamp(min=0.0) * (
        d_omega / math.pi
    )

    pref_dirs = irr_dirs.reshape(-1, 3)  # (2048, 3)
    up_ref = torch.where(
        pref_dirs[:, 1:2].abs() < 0.99,
        torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=cpu),
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=cpu),
    )
    tang_x = normalize(torch.linalg.cross(up_ref, pref_dirs))
    tang_y = torch.linalg.cross(pref_dirs, tang_x)

    xi = _hammersley_2d(n_samples, cpu)
    u1 = xi[:, 0].view(1, 1, n_samples)
    u2 = xi[:, 1].view(1, 1, n_samples)
    phi_s = (2.0 * math.pi) * u1

    r_vals = torch.tensor([0.25, 0.50, 0.75, 1.00], dtype=torch.float32, device=cpu).view(4, 1, 1)
    a2 = (r_vals * r_vals) ** 2
    cos_t = torch.sqrt(((1.0 - u2) / (1.0 + (a2 - 1.0) * u2).clamp(min=1e-7)).clamp(0.0, 1.0))
    sin_t = torch.sqrt((1.0 - cos_t * cos_t).clamp(min=0.0))
    hx = (torch.cos(phi_s) * sin_t).unsqueeze(-1)
    hy = (torch.sin(phi_s) * sin_t).unsqueeze(-1)
    hz = cos_t.unsqueeze(-1)

    n_exp = pref_dirs.view(1, 2048, 1, 3)
    h_world = normalize(hx * tang_x.view(1, 2048, 1, 3) + hy * tang_y.view(1, 2048, 1, 3) + hz * n_exp)
    vdoth = (n_exp * h_world).sum(dim=-1, keepdim=True).clamp(min=0.0)
    l_world = normalize(2.0 * vdoth * h_world - n_exp)
    ndotl = (n_exp * l_world).sum(dim=-1, keepdim=True).clamp(min=0.0)

    u = torch.atan2(l_world[..., 2], l_world[..., 0]) * (1.0 / (2.0 * math.pi)) + 0.5
    u = u - torch.floor(u)
    v = torch.acos(l_world[..., 1].clamp(-1.0, 1.0)) * (1.0 / math.pi)
    grid = torch.stack([u * 2.0 - 1.0, v * 2.0 - 1.0], dim=-1).contiguous()
    w_norm = (
        ndotl.squeeze(-1).unsqueeze(1) / ndotl.sum(dim=2, keepdim=True).clamp(min=1e-6).permute(0, 3, 1, 2)
    ).contiguous()

    # Split-Sum 2D BRDF LUT (2, 128, 128)
    eval_size = 64
    xs = torch.linspace(1e-3, 1.0, eval_size, dtype=torch.float32, device=cpu)
    ys = torch.linspace(0.04, 1.0, eval_size, dtype=torch.float32, device=cpu)
    g_rough, g_ndotv = torch.meshgrid(ys, xs, indexing="ij")
    xi_lut = _hammersley_2d(64, cpu)
    lu1 = xi_lut[:, 0].view(1, 1, -1)
    lu2 = xi_lut[:, 1].view(1, 1, -1)
    a = (g_rough * g_rough).unsqueeze(-1)
    la2 = a * a
    lphi = (2.0 * math.pi) * lu1
    lcos = torch.sqrt(((1.0 - lu2) / (1.0 + (la2 - 1.0) * lu2).clamp(min=1e-7)).clamp(0.0, 1.0))
    lsin = torch.sqrt((1.0 - lcos * lcos).clamp(min=0.0))
    lhx, lhz = torch.cos(lphi) * lsin, lcos
    vx = torch.sqrt((1.0 - g_ndotv * g_ndotv).clamp(min=0.0)).unsqueeze(-1)
    vz = g_ndotv.unsqueeze(-1)
    lvdoth = (vx * lhx + vz * lhz).clamp(0.0, 1.0)
    lz = 2.0 * lvdoth * lhz - vz
    lndotl = lz.clamp(min=0.0)
    lndoth = lhz.clamp(min=1e-5)
    k_ibl = 0.5 * a
    g1_v = vz / (vz * (1.0 - k_ibl) + k_ibl).clamp(min=1e-6)
    g1_l = lndotl / (lndotl * (1.0 - k_ibl) + k_ibl).clamp(min=1e-6)
    hit = (lz > 0.0).to(torch.float32)
    g_vis = hit * (g1_v * g1_l * lvdoth) / (lndoth * vz).clamp(min=1e-6)
    fc = (1.0 - lvdoth).clamp(0.0, 1.0) ** 5
    scale_a = ((1.0 - fc) * g_vis).mean(dim=-1)
    bias_b = (fc * g_vis).mean(dim=-1)
    tot = (scale_a + bias_b).clamp(min=1.0)
    lut_64 = torch.stack([(scale_a / tot).clamp(0.0, 1.0), (bias_b / tot).clamp(0.0, 1.0)], dim=0)
    brdf_lut = F.interpolate(
        lut_64.unsqueeze(0), size=(128, 128), mode="bilinear", align_corners=True
    ).squeeze(0).contiguous()

    return cos_mat.contiguous(), grid, w_norm, brdf_lut


def load_hdr_environment(
    path: str | Path,
    device: torch.device | str | None = None,
    indirect_clamp: float = 32.0,
) -> EnvironmentIBL:
    """Load an equirectangular Radiance `.hdr` image and pre-convolve a Split-Sum `EnvironmentIBL`."""
    target_dev = default_device(device)
    env_cpu = parse_rgbe_hdr(path, device="cpu")  # (3, H, W)
    _, h_in, w_in = env_cpu.shape

    # Extract peak solid-angle-weighted sun direction & color
    v_lin = (torch.arange(h_in, dtype=torch.float32) + 0.5) / float(h_in)
    sin_row = torch.sin(v_lin * math.pi).unsqueeze(1)
    lum = (0.2126 * env_cpu[0] + 0.7152 * env_cpu[1] + 0.0722 * env_cpu[2]) * sin_row
    flat_peak = int(torch.argmax(lum).item())
    py, px = flat_peak // w_in, flat_peak % w_in
    u_peak = (float(px) + 0.5) / float(w_in)
    v_peak = (float(py) + 0.5) / float(h_in)
    phi_p = (u_peak - 0.5) * (2.0 * math.pi)
    theta_p = v_peak * math.pi
    sun_dir = normalize(
        torch.tensor(
            [
                math.sin(theta_p) * math.cos(phi_p),
                math.cos(theta_p),
                math.sin(theta_p) * math.sin(phi_p),
            ],
            dtype=torch.float32,
        )
    )
    peak_rgb = env_cpu[:, py, px].clamp(min=0.05)
    sun_color = (float(peak_rgb[0].item()), float(peak_rgb[1].item()), float(peak_rgb[2].item()))

    # Resample clamped indirect HDR source to (3, 64, 128) & (3, 32, 64) for firefly-free Split-Sum IBL
    clamped = env_cpu.clamp(min=0.0, max=float(indirect_clamp)).unsqueeze(0)
    interp_mode = "area" if (h_in >= 64 and w_in >= 128) else "bilinear"
    if interp_mode == "area":
        ibl_src = F.interpolate(clamped, size=(64, 128), mode="area").squeeze(0)
        ibl_32 = F.interpolate(ibl_src.unsqueeze(0), size=(32, 64), mode="area").squeeze(0)
    else:
        ibl_src = F.interpolate(clamped, size=(64, 128), mode="bilinear", align_corners=False).squeeze(0)
        ibl_32 = F.interpolate(ibl_src.unsqueeze(0), size=(32, 64), mode="bilinear", align_corners=False).squeeze(0)

    cos_mat, grid, w_norm, brdf_lut = _cached_hdr_ibl_tables_cpu(32)
    irr_flat = cos_mat @ ibl_32.permute(1, 2, 0).reshape(-1, 3)
    irradiance_map = irr_flat.reshape(32, 64, 3).permute(2, 0, 1).contiguous()

    ibl_blurred = F.avg_pool2d(
        F.pad(ibl_src.unsqueeze(0), (1, 1, 1, 1), mode="replicate"),
        kernel_size=3,
        stride=1,
    )
    src_batch = torch.cat([ibl_src.unsqueeze(0), ibl_blurred.expand(3, -1, -1, -1)], dim=0)
    sampled = F.grid_sample(src_batch, grid, mode="bilinear", padding_mode="border", align_corners=False)
    mips_32 = (sampled * w_norm).sum(dim=-1).reshape(4, 3, 32, 64)
    mips_pad = torch.cat([mips_32[..., -1:], mips_32, mips_32[..., :1]], dim=-1)
    mips_up = F.interpolate(mips_pad, size=(64, 132), mode="bilinear", align_corners=False)[..., 2:-2]
    prefiltered_mips = torch.cat([ibl_src.unsqueeze(0), mips_up], dim=0).contiguous()

    if target_dev.type != "cpu":
        n0 = env_cpu.numel()
        n1 = irradiance_map.numel()
        n2 = prefiltered_mips.numel()
        n3 = brdf_lut.numel()
        packed = torch.cat(
            [
                env_cpu.reshape(-1),
                irradiance_map.reshape(-1),
                prefiltered_mips.reshape(-1),
                brdf_lut.reshape(-1),
                sun_dir.reshape(-1),
            ],
            dim=0,
        ).to(target_dev)
        o0, o1, o2, o3 = n0, n0 + n1, n0 + n1 + n2, n0 + n1 + n2 + n3
        return EnvironmentIBL(
            env_map=packed[:o0].reshape_as(env_cpu),
            irradiance_map=packed[o0:o1].reshape_as(irradiance_map),
            prefiltered_mips=packed[o1:o2].reshape_as(prefiltered_mips),
            brdf_lut=packed[o2:o3].reshape_as(brdf_lut),
            sun_dir=packed[o3:].reshape_as(sun_dir),
            sun_color=sun_color,
        )

    return EnvironmentIBL(
        env_map=env_cpu,
        irradiance_map=irradiance_map,
        prefiltered_mips=prefiltered_mips,
        brdf_lut=brdf_lut,
        sun_dir=sun_dir,
        sun_color=sun_color,
    )
