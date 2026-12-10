"""Regression coverage for the offline photo fitter and calibrated comparison."""

import json

import pytest
import torch

from torchgfx.fit_splats import (
    BUNDLED_CAPTURE, compare, export_ply, fit, GaussianCloud, initialize_cloud,
    load_capture, SplatPipeline,
)
from torchgfx.splat_viewer import FittedViewer


def test_fit_and_inspect_bundled_capture(tmp_path):
    capture = load_capture(BUNDLED_CAPTURE, torch.device("cpu"), fit_size=48)
    assert (len(capture.train), len(capture.heldout)) == (30, 3)
    assert {p.name for p in capture.train}.isdisjoint(p.name for p in capture.heldout)
    assert capture.heldout[0].rgb.shape == (160, 160, 3)
    pipe = SplatPipeline(depth_test=False)
    cloud = initialize_cloud(capture.train, 120)
    baselines = [compare(pipe, cloud, p) for p in capture.heldout]
    fit(cloud, capture.train, steps=35)
    output = tmp_path / "export" / "duck.ply"
    export_ply(cloud, output)
    saved = GaussianCloud.load_ply(output, device="cpu")
    comparisons = [compare(pipe, saved, p) for p in capture.heldout]
    for photo, (frame, score), (_, before) in zip(capture.heldout, comparisons, baselines):
        original, _ = compare(pipe, cloud, photo)
        torch.testing.assert_close(frame.color, original.color)
        assert score > before + 2

    viewer = FittedViewer(capture, saved, pipe, comparisons, baselines, output)
    after = viewer.draw()
    viewer.action("stage")
    before = viewer.draw()
    # The photo stays fixed while the right panel switches to the initial cloud.
    photo_box, fit_box = (26, 195, 472, 549), (488, 195, 934, 549)
    assert after.crop(photo_box).tobytes() == before.crop(photo_box).tobytes()
    assert after.crop(fit_box).tobytes() != before.crop(fit_box).tobytes()
    viewer.action("previous")
    assert viewer.index == 2
    viewer.action("next")
    assert viewer.index == 0
    viewer.action("orbit")
    assert viewer.mode == "orbit"
    # A 960x804 window letterboxes the 960x604 canvas with 100pt top/bottom margins.
    output.unlink()
    assert viewer.click(850, 145, 960, 804)
    assert output.is_file() and viewer.status == "Exported duck.ply"


def test_repeated_photo_across_splits_is_rejected(tmp_path):
    data = json.loads(BUNDLED_CAPTURE.read_text())
    frame = dict(data["frames"][0], file=str(BUNDLED_CAPTURE.parent / data["frames"][0]["file"]))
    data["frames"] = [frame, dict(frame, split="heldout")]
    manifest = tmp_path / "capture.json"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate photograph"):
        load_capture(manifest, torch.device("cpu"))
