"""SDL comparison and orbit viewer for a fitted object capture."""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

from .display import OrbitController, SDL3Window
from .fit_splats import BACKGROUND, export_ply, render
from .math3d import Camera
from .resources import Framebuffer
from .splat import GaussianCloud, SplatPipeline


SIZE = (960, 604)
PAPER = (245, 244, 239)
INK = (27, 36, 41)
MUTED = (77, 87, 92)
LINE = (196, 199, 193)
ACCENT = (21, 79, 65)
STAGE = tuple(round(c * 255) for c in BACKGROUND)
BUTTONS = {
    "compare": (26, 101, 172, 143),
    "orbit": (181, 101, 293, 143),
    "export": (789, 25, 934, 69),
    "previous": (807, 101, 863, 143),
    "next": (871, 101, 934, 143),
    "stage": (756, 155, 934, 190),
}


def _rgb_image(rgb: torch.Tensor) -> Image.Image:
    pixels = (rgb.detach().clamp(0, 1) * 255 + .5).byte().cpu().numpy()
    return Image.fromarray(pixels)


class FittedViewer:
    def __init__(
        self, capture, cloud: GaussianCloud, pipe: SplatPipeline,
        comparisons: list[tuple[Framebuffer, float]], baselines: list[tuple[Framebuffer, float]], output: Path, metric_label: str = "Foreground PSNR",
    ) -> None:
        self.metric_label = metric_label
        self.capture = capture
        self.cloud = cloud
        self.pipe = pipe
        self.output = output
        self.index = 0
        self.mode = "compare"
        self.show_initial = False
        self.status = ""
        self.photos = [_rgb_image(p.rgb) for p in capture.heldout]
        self.fits = [_rgb_image(fb.color[..., :3]) for fb, _ in comparisons]
        self.scores = [score for _, score in comparisons]
        self.initial_fits = [_rgb_image(fb.color[..., :3]) for fb, _ in baselines]
        self.initial_scores = [score for _, score in baselines]
        self.fonts = {s: ImageFont.load_default(size=s) for s in (15, 17, 19, 32)}
        self.orbit = OrbitController()
        self.reset_orbit()

    def reset_orbit(self) -> None:
        camera = self.capture.heldout[self.index].camera
        self.orbit_basis = None
        if hasattr(camera, "intrinsics"):
            # SfM can use any world-up axis. Orbit about the geometry under the photo center.
            self.orbit_basis = camera.view[:3, :3].T
            relative = (self.cloud.means3d[::8] - camera.eye) @ self.orbit_basis
            depth = -relative[:, 2]
            central = (depth > camera.near) & (relative[:, :2].abs().amax(1) < depth*.14)
            distance = float(depth[central].median()) if central.any() else 1.
            self.orbit_pivot = camera.eye - self.orbit_basis[:, 2]*distance
            self.orbit_scale = distance/4.5
            self.orbit.yaw = self.orbit.pitch = 0.
            self.orbit.radius = 4.5
            self.orbit.target = (0., 0., 0.)
            self.orbit.fov_deg = math.degrees(camera.fov_y)
            return
        x, y, z = (camera.eye - camera.target).tolist()
        radius = math.sqrt(x*x + y*y + z*z)
        self.orbit.radius = radius
        self.orbit.yaw = math.atan2(x, z)
        self.orbit.pitch = math.asin(y/radius)
        self.orbit.target = tuple(camera.target.tolist())
        self.orbit.fov_deg = math.degrees(camera.fov_y)

    def action(self, name: str) -> None:
        self.status = ""
        if name == "export":
            try:
                export_ply(self.cloud, self.output)
                self.status = f"Exported {self.output.name}"
            except OSError as exc:
                self.status = f"Export failed: {exc.strerror}"
        elif name in ("previous", "next"):
            self.index = (self.index + (1 if name == "next" else -1)) % len(self.photos)
            self.mode = "compare"
            self.reset_orbit()
        elif name in ("compare", "orbit"):
            self.mode = name
            self.reset_orbit()
        elif name == "stage" and self.mode == "compare":
            self.show_initial = not self.show_initial

    @torch.no_grad()
    def draw(self) -> Image.Image:
        page = Image.new("RGB", SIZE, PAPER)
        draw = ImageDraw.Draw(page)

        def label(x, y, text, size=17, fill=INK, anchor="lm"):
            draw.text((x, y), text, font=self.fonts[size], fill=fill, anchor=anchor)

        def button(key, text, active=False):
            box = BUTTONS[key]
            draw.rounded_rectangle(box, radius=7, fill=ACCENT if active else PAPER, outline=ACCENT if active else LINE)
            label((box[0]+box[2])/2, (box[1]+box[3])/2, text, fill="white" if active else INK, anchor="mm")

        label(26, 38, self.capture.name, 32)
        label(27, 75, f"{self.capture.train_count} training photos   /   {len(self.photos)} held out   /   {len(self.cloud):,} Gaussians", 17, MUTED)
        button("export", "Export PLY   E", True)
        draw.line((26, 91, 934, 91), fill=LINE)
        comparing = self.mode == "compare"
        button("compare", "Compare   C", comparing)
        button("orbit", "Orbit   O", not comparing)
        label(785, 122, f"Held-out view  {self.index+1} / {len(self.photos)}", anchor="rm")
        button("previous", "<")
        button("next", ">")

        def panel(x, width, title, img):
            label(x, 173, title, 19)
            box = (x, 195, x+width, 549)
            draw.rounded_rectangle(box, radius=8, fill=STAGE)
            tile = ImageOps.contain(img, (width-8, 350), method=Image.Resampling.BILINEAR)
            page.paste(tile, (x+(width-tile.width)//2, 195+(354-tile.height)//2))

        if comparing:
            panel(26, 446, "Held-out photograph", self.photos[self.index])
            if self.show_initial:
                panel(488, 446, "Initial splats", self.initial_fits[self.index])
                score = self.initial_scores[self.index]
            else:
                panel(488, 446, "Fitted splats", self.fits[self.index])
                score = self.scores[self.index]
            button("stage", "Show fit   Space" if self.show_initial else "Show initial   Space")
            hint = f"{self.capture.heldout[self.index].name}   /   Matched camera"
            metric = f"{self.metric_label}   {score:.1f} dB"
        else:
            h = 338
            w = 674
            camera = self.orbit.to_camera(w/h, self.cloud.device)
            if self.orbit_basis is not None:
                calibrated = self.capture.heldout[self.index].camera
                camera = Camera.create(
                    self.orbit_pivot + self.orbit_scale*(self.orbit_basis @ camera.eye),
                    self.orbit_pivot, self.orbit_basis @ camera.up,
                    self.orbit.fov_deg, w/h, calibrated.near, calibrated.far)
            frame = render(self.pipe, self.cloud, camera, w, h)
            panel(26, 908, "Free orbit", _rgb_image(frame.color[..., :3]))
            hint = "Drag to orbit   /   Scroll to zoom"
            metric = "C   Return to photo"
        label(26, 576, hint, 15, MUTED)
        label(934, 576, self.status or metric, 17, ACCENT, "rm")
        return page

    def click(self, x: float, y: float, window_w: int, window_h: int) -> bool:
        # SDL event coordinates are in window points. Undo the logical letterbox.
        scale = min(window_w / SIZE[0], window_h / SIZE[1])
        px = (x - (window_w - SIZE[0] * scale)/2) / scale
        py = (y - (window_h - SIZE[1] * scale)/2) / scale
        for name, (left, top, right, bottom) in BUTTONS.items():
            if left <= px <= right and top <= py <= bottom and (name != "stage" or self.mode == "compare"):
                self.action(name)
                return True
        return self.mode == "compare"

    def draw_state(self) -> tuple:
        orbit = (self.orbit.yaw, self.orbit.pitch, self.orbit.radius) if self.mode == "orbit" else ()
        return self.mode, self.index, self.show_initial, self.status, orbit


def open_viewer(capture, cloud, pipe, comparisons, baselines, output, metric_label="Foreground PSNR") -> None:
    viewer = FittedViewer(capture, cloud, pipe, comparisons, baselines, output, metric_label)
    window = SDL3Window(*SIZE, title="TorchGFX · Splat fitter")
    window.orbit = viewer.orbit
    keys = {
        ord("c"): "compare", ord("o"): "orbit", ord("e"): "export", ord(" "): "stage",
        window._sdl.SDLK_LEFT: "previous", window._sdl.SDLK_RIGHT: "next",
    }

    def on_key(key):
        if key in keys:
            viewer.action(keys[key])

    def on_click(x, y):
        return viewer.click(x, y, window.window_width, window.window_height)

    cached_state = None
    frame = None
    last_presented = 0.
    try:
        while window.poll_events(on_key, on_click):
            state = viewer.draw_state()
            changed = state != cached_state
            if changed:
                pixels = np.array(viewer.draw().convert("RGBA"))
                color = torch.from_numpy(pixels).float() / 255
                frame = Framebuffer(color=color, depth=torch.ones(color.shape[:2]))
                cached_state = state
            now = time.monotonic()
            if changed or window.resized or now - last_presented >= .5:
                window.present(frame)
                last_presented = now
            time.sleep(.016)
    finally:
        window.close()
