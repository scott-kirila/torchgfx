import struct

import numpy as np
import pytest
import torch
from PIL import Image

from torchgfx.colmap import PinholeCamera, load_scene
from torchgfx.fit_splats import BACKGROUND, render
from torchgfx.splat import GaussianCloud, SplatPipeline


def test_colmap_projection_split_and_training_track_colors(tmp_path):
    model = tmp_path / "sparse" / "0"
    model.mkdir(parents=True)
    photos = tmp_path / "images"
    photos.mkdir()
    world = np.array([0.4, 0.6, 4.0])
    with (model / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<QiiQQ4d", 1, 45, 1, 60, 40, 30.0, 28.0, 29.0, 17.0))
    with (model / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 9))
        for i in reversed(range(9)):
            # Nonzero baseline, non-identity quaternion, independent focal lengths, principal-point offset.
            t = [0.1 * i, 0.2, 0.3]
            local = np.array([-world[1], world[0], world[2]]) + t
            xy = local[:2] / local[2] * [30, 28] + [29, 17]
            q = [2**-0.5, 0, 0, 2**-0.5]
            name = f"{i:02d}.png"
            Image.new("RGB", (60, 40), (255, 0, 0) if i % 8 == 0 else (0, 160, 240)).save(photos / name)
            f.write(struct.pack("<i7di", i + 301, *q, *t, 45) + name.encode() + b"\0")
            f.write(struct.pack("<Qddq", 1, *xy, 10501))
    with (model / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<QQ3d3BdQ", 1, 10501, *world, 255, 0, 0, 0.0, 9))
        for i in range(9):
            f.write(struct.pack("<ii", i + 301, 0))
    train, test, xyz, color, _ = load_scene(tmp_path, 60, torch.device("cpu"))
    assert [v.path.name for v in test] == ["00.png", "08.png"]
    assert len(train) == 7
    np.testing.assert_allclose(xyz[0], world)
    np.testing.assert_allclose(color[0], np.array([0, 160, 240]) / 255)
    clip = train[0].camera.vp @ torch.tensor([*world, 1.0], dtype=torch.float32)
    u, v = (clip[:2] / clip[3]).tolist()
    np.testing.assert_allclose(
        [(u + 1) * 30, (1 - v) * 20], [29 + 30 * (-0.6 + 0.1) / 4.3, 17 + 28 * (0.4 + 0.2) / 4.3], atol=1e-5
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal required")
def test_metal_fit_compositor_backprop_matches_torch():
    from torchgfx.splat_fit_metal import render_rgb

    camera_args = ((0, 0, 3), (0, 0, -1), (0, 1, 0), (0.91, 1.15, 0.44, 0.52))
    cpu, gpu = (PinholeCamera(*camera_args, dev) for dev in ("cpu", "mps"))
    a = GaussianCloud.random_cloud(
        16, bounds=0.4, scale_mean=0.15, opacity=0.41, sh_degree=1, trainable=True, device="cpu"
    )
    b = GaussianCloud.concat([a], trainable=True).to("mps")
    ref = render(SplatPipeline(depth_test=False), a, cpu, 37, 23).color[..., :3]
    got = render_rgb(b, gpu, 37, 23, BACKGROUND)
    torch.testing.assert_close(got.cpu(), ref, atol=2e-5, rtol=1e-4)
    incoming = torch.randn(ref.shape, generator=torch.Generator().manual_seed(32))
    (ref * incoming).sum().backward()
    (got * incoming.to("mps")).sum().backward()
    for i, j in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(i.grad, j.grad.cpu(), rtol=0.002, atol=0.001)


def test_off_axis_crop_matches_full_frame():
    cam = PinholeCamera((1, 2, -4), (0.2, -0.1, 1), (0, 1, 0), (0.9, 1.4, 0.36, 0.61), "cpu")
    x, y, w, h = 73, 11, 24, 39
    crop = cam.crop(126, 80, x, y, w, h)
    pts = torch.tensor([[1.0, 2.0, 1.0, 1.0], [2.0, 0.0, 4.0, 1.0]])

    def pixels(c, width, height):
        clip = pts @ c.vp.T
        ndc = clip[:, :2] / clip[:, 3:]
        return (ndc * torch.tensor([1.0, -1.0]) + 1) * torch.tensor([width / 2, height / 2])

    torch.testing.assert_close(pixels(crop, w, h), pixels(cam, 126, 80) - torch.tensor([x, y]))
    origins, directions, uv = crop.generate_rays(h, w)
    point = torch.cat([origins[7, 5] + directions[7, 5] * 3, torch.ones(1)])[None]
    clip = point @ crop.vp.T
    expected = torch.stack((uv[7, 5, 0] * 2 - 1, 1 - uv[7, 5, 1] * 2))
    torch.testing.assert_close(clip[0, :2] / clip[0, 3], expected, atol=1e-5, rtol=1e-5)
