"""Two renderers with matched pinhole cameras, linear color and directional lights."""

import drjit as dr
import mitsuba as mi
import numpy as np
import torch
from plate_asset import camera_eye, direction

import torchgfx as gfx

FOV = 35.0
SUN = (3.0, 3.0, 3.0)
SKY = 0.19
MAPS = ("base_color", "normalmap", "roughness", "metallic")


class Raster:
    def __init__(self, device):
        self.device = device
        self.pipe = gfx.PBRPipeline()
        self.env = gfx.EnvironmentIBL.from_equirect(torch.full((3, 32, 64), SKY, device=device))

    def render(self, mesh, mat, shot, width):
        yaw, pitch, az, el = shot
        height = round(width * 9 / 16)
        camera = gfx.Camera.create(
            eye=camera_eye(yaw, pitch),
            target=(0, 0, 0),
            up=(0, 1, 0),
            fov_deg=FOV,
            aspect=width / height,
            device=self.device,
        )
        return self.pipe.render_scene(
            width, height, camera, [(mesh, None, mat)], self.env, sun_dir=direction(az, el), sun_color=SUN
        )


def choose_variant():
    variants = mi.variants()
    for name, backend in (("metal_ad_rgb", "Metal"), ("cuda_ad_rgb", "CUDA"), ("llvm_ad_rgb", "LLVM")):
        if name in variants and dr.has_backend(getattr(dr.JitBackend, backend)):
            mi.set_variant(name)
            return
    raise RuntimeError("Mitsuba needs an available Metal, CUDA or LLVM backend")


class Tracer:
    def __init__(self, mesh, maps, width, detailed=False):
        def bitmap(t):
            return {
                "type": "bitmap",
                "bitmap": mi.Bitmap(t.detach().cpu().contiguous().numpy()),
                "raw": True,
                "to_uv": mi.ScalarAffineTransform3f.translate([0, 1])
                @ mi.ScalarAffineTransform3f.scale([1, -1]),
            }

        a, n, r, m = maps
        bsdf = {
            "type": "principled",
            "base_color": bitmap(a),
            "roughness": bitmap(r),
            "metallic": bitmap(m),
        }
        if not detailed:
            bsdf = {"type": "normalmap", "normalmap": bitmap(n), "material": bsdf}
        props = mi.Properties()
        props["bsdf"] = mi.load_dict(bsdf)
        shape = mi.Mesh(
            "plate",
            mesh.num_vertices,
            mesh.num_faces,
            props,
            has_vertex_normals=True,
            has_vertex_texcoords=True,
        )
        data = mi.traverse(shape)
        for k, t in (
            ("vertex_positions", mesh.vertices),
            ("faces", mesh.faces.int()),
            ("vertex_normals", mesh.normals),
            ("vertex_texcoords", mesh.uvs),
        ):
            data[k] = t.numpy().ravel()
        data.update()
        self.scene = mi.load_dict(
            {
                "type": "scene",
                "plate": shape,
                "integrator": {"type": "prb", "max_depth": 3},
                "sensor": {
                    "type": "perspective",
                    "fov": FOV,
                    "fov_axis": "y",
                    "film": {
                        "type": "hdrfilm",
                        "width": width,
                        "height": round(width * 9 / 16),
                        "rfilter": {"type": "box"},
                    },
                },
                "sky": {"type": "constant", "radiance": {"type": "rgb", "value": [SKY] * 3}},
                "key": {"type": "directional", "irradiance": {"type": "rgb", "value": list(SUN)}},
            }
        )
        self.params = mi.traverse(self.scene)
        parameter_names = tuple(self.params.keys())
        self.map_keys = [
            next(
                (k for k in parameter_names if k.startswith("plate.") and k.endswith(s + ".data")),
                None,
            )
            for s in MAPS
        ]

    def set_shot(self, shot):
        yaw, pitch, az, el = shot
        self.params["sensor.to_world"] = mi.Transform4f.look_at(
            origin=camera_eye(yaw, pitch), target=(0, 0, 0), up=(0, 1, 0)
        )
        ray = -np.array(direction(az, el))
        self.params["key.to_world"] = mi.Transform4f.look_at(origin=(0, 0, 0), target=ray, up=(0, 1, 0))
        self.params.update()

    def reference(self, shot, spp, seed):
        self.set_shot(shot)
        return torch.from_numpy(mi.render(self.scene, spp=spp, seed=seed).numpy().copy())

    def backward(self, maps, shot, target, mask, spp, seed):
        self.set_shot(shot)
        values = [mi.TensorXf(x.detach().cpu().contiguous().numpy()) for x in maps]
        for key, value in zip(self.map_keys, values):
            dr.enable_grad(value)
            self.params[key] = value
        self.params.update()
        pred = mi.render(self.scene, self.params, spp=spp, seed=seed)
        delta = dr.log(1 + dr.maximum(pred, 0)) - mi.TensorXf(target.numpy())
        loss = dr.sum(dr.square(delta) * mi.TensorXf(mask.numpy())) / (3 * float(mask.sum()))
        dr.backward(loss)
        grads = [torch.from_numpy(dr.grad(v).numpy().copy()).to(t.device) for v, t in zip(values, maps)]
        torch.autograd.backward(maps, grads)
        return float(loss.array[0])
