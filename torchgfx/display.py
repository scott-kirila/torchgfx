"""Presentation backends: Native SDL3 streaming-texture window & FFmpeg MP4/GIF recorder."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable

import torch

from .math3d import Camera
from .resources import Framebuffer
from .unified import UnifiedBuffer


@dataclass
class OrbitController:
    """Interactive spherical orbit camera controller driven by SDL3 mouse & wheel events."""

    yaw: float = 0.45
    pitch: float = 0.32
    radius: float = 4.5
    target: tuple[float, float, float] = (0.0, 0.1, 0.0)
    fov_deg: float = 50.0
    dragging: bool = False

    def to_camera(self, aspect: float, device) -> Camera:
        cp = math.cos(self.pitch)
        sp = math.sin(self.pitch)
        cy = math.cos(self.yaw)
        sy = math.sin(self.yaw)
        tx, ty, tz = self.target
        eye = (
            tx + self.radius * cp * sy,
            ty + self.radius * sp,
            tz + self.radius * cp * cy,
        )
        return Camera.create(
            eye=eye,
            target=self.target,
            fov_deg=self.fov_deg,
            aspect=aspect,
            device=device,
        )


class SDL3Window:
    """Native SDL3 Metal-backed swapchain presenter using direct `(H, W, 4)` tensor pointer upload."""

    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        title: str = "TorchGFX (SDL3 + Metal)",
        render_scale: float = 1.0,
    ) -> None:
        # Disable PySDL3 startup HTTP version check & wiki doc scraper
        os.environ.setdefault("SDL_DOC_GENERATOR", "0")
        os.environ.setdefault("SDL_CHECK_VERSION", "0")
        import sdl3

        self._sdl = sdl3
        self.render_scale = float(render_scale)
        self.window_width = width
        self.window_height = height
        self.pixel_width = width
        self.pixel_height = height
        self.dpi_scale = 1.0
        self.fb_width = max(64, int(round(width * self.render_scale)))
        self.fb_height = max(64, int(round(height * self.render_scale)))
        self.base_title = title
        self._tex_width = self.fb_width
        self._tex_height = self.fb_height

        if not sdl3.SDL_Init(sdl3.SDL_INIT_VIDEO):
            err = sdl3.SDL_GetError()
            msg = err.decode("utf-8", errors="replace") if err else "Unknown SDL3 init error"
            raise RuntimeError(f"SDL_Init failed: {msg}")

        flags = getattr(sdl3, "SDL_WINDOW_HIGH_PIXEL_DENSITY", 0) | getattr(sdl3, "SDL_WINDOW_RESIZABLE", 0)
        self._window = sdl3.SDL_CreateWindow(title.encode("utf-8"), width, height, flags)
        if not self._window:
            raise RuntimeError("SDL_CreateWindow failed (ensure a graphical macOS session is active).")

        self._renderer = sdl3.SDL_CreateRenderer(self._window, None)
        if not self._renderer:
            raise RuntimeError("SDL_CreateRenderer failed.")

        self._sync_window_metrics(update_fb=True)

        self._texture = sdl3.SDL_CreateTexture(
            self._renderer,
            sdl3.SDL_PIXELFORMAT_RGBA32,
            sdl3.SDL_TEXTUREACCESS_STREAMING,
            self.fb_width,
            self.fb_height,
        )
        if not self._texture:
            raise RuntimeError("SDL_CreateTexture failed.")
        self._tex_width = self.fb_width
        self._tex_height = self.fb_height
        self._apply_logical_presentation(self.fb_width, self.fb_height)

        self._event = sdl3.SDL_Event()
        self.orbit = OrbitController()
        self.paused = False
        self.mode_index = 0
        self.resized = False
        self._closed = False
        self._present_buf: UnifiedBuffer | None = None

    def _apply_logical_presentation(self, logical_w: int, logical_h: int) -> None:
        sdl = self._sdl
        set_logical = getattr(sdl, "SDL_SetRenderLogicalPresentation", None)
        letterbox_mode = getattr(sdl, "SDL_LOGICAL_PRESENTATION_LETTERBOX", 2)
        if set_logical is not None and self._renderer:
            set_logical(self._renderer, int(logical_w), int(logical_h), letterbox_mode)

    def _sync_window_metrics(self, update_fb: bool = True) -> None:
        """Query window logical size and Retina HiDPI pixel dimensions via SDL_GetWindowSizeInPixels."""
        sdl = self._sdl
        if not self._window:
            return
        w_pt = ctypes.c_int(self.window_width)
        h_pt = ctypes.c_int(self.window_height)
        if hasattr(sdl, "SDL_GetWindowSize"):
            sdl.SDL_GetWindowSize(self._window, ctypes.byref(w_pt), ctypes.byref(h_pt))
        if w_pt.value > 0 and h_pt.value > 0:
            self.window_width = int(w_pt.value)
            self.window_height = int(h_pt.value)

        w_px = ctypes.c_int(self.window_width)
        h_px = ctypes.c_int(self.window_height)
        if hasattr(sdl, "SDL_GetWindowSizeInPixels"):
            sdl.SDL_GetWindowSizeInPixels(self._window, ctypes.byref(w_px), ctypes.byref(h_px))
        if w_px.value > 0 and h_px.value > 0:
            self.pixel_width = int(w_px.value)
            self.pixel_height = int(h_px.value)
        else:
            self.pixel_width = self.window_width
            self.pixel_height = self.window_height
        self.dpi_scale = float(self.pixel_width) / float(max(self.window_width, 1))

        if update_fb:
            self.fb_width = max(64, int(round(self.window_width * self.render_scale)))
            self.fb_height = max(64, int(round(self.window_height * self.render_scale)))
            self._apply_logical_presentation(self.fb_width, self.fb_height)

    def poll_events(
        self,
        on_key: Callable[[int], None] | None = None,
        on_click: Callable[[float, float], bool] | None = None,
    ) -> bool:
        """Process SDL3 input & window resize events; returns False when the window should close."""
        sdl = self._sdl
        ev = self._event
        ev_resized = getattr(sdl, "SDL_EVENT_WINDOW_RESIZED", 518)
        ev_pixel_changed = getattr(sdl, "SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED", 519)
        self.resized = False
        while sdl.SDL_PollEvent(ctypes.byref(ev)):
            etype = ev.type
            if etype == sdl.SDL_EVENT_QUIT:
                return False
            if etype in (ev_resized, ev_pixel_changed):
                prev_size = (self.fb_width, self.fb_height, self.pixel_width, self.pixel_height)
                self._sync_window_metrics(update_fb=True)
                if (self.fb_width, self.fb_height, self.pixel_width, self.pixel_height) != prev_size:
                    self.resized = True
            elif etype == sdl.SDL_EVENT_KEY_DOWN:
                key = ev.key.key
                if key == getattr(sdl, "SDLK_ESCAPE", 27):
                    return False
                if key == getattr(sdl, "SDLK_SPACE", 32):
                    self.paused = not self.paused
                elif ord("1") <= key <= ord("9"):
                    self.mode_index = key - ord("1")
                if on_key is not None:
                    on_key(key)
            elif etype == sdl.SDL_EVENT_MOUSE_BUTTON_DOWN:
                if ev.button.button == 1:
                    consumed = on_click is not None and on_click(float(ev.button.x), float(ev.button.y))
                    self.orbit.dragging = not consumed
            elif etype == sdl.SDL_EVENT_MOUSE_BUTTON_UP:
                if ev.button.button == 1:
                    self.orbit.dragging = False
            elif etype == sdl.SDL_EVENT_MOUSE_MOTION:
                if self.orbit.dragging:
                    self.orbit.yaw -= float(ev.motion.xrel) * 0.007
                    self.orbit.pitch = max(-1.35, min(1.35, self.orbit.pitch + float(ev.motion.yrel) * 0.007))
            elif etype == sdl.SDL_EVENT_MOUSE_WHEEL:
                self.orbit.radius = max(1.4, min(18.0, self.orbit.radius - float(ev.wheel.y) * 0.35))
        return True

    def set_hud_title(self, hud_suffix: str) -> None:
        """Update the SDL3 window title bar with `base_title | hud_suffix`."""
        if hud_suffix and self._window:
            full_title = f"{self.base_title} | {hud_suffix}"
            self._sdl.SDL_SetWindowTitle(self._window, full_title.encode("utf-8"))

    def present(self, fb: Framebuffer, hud_suffix: str = "") -> None:
        """Upload `(H, W, 4)` RGBA8 tensor directly via zero-copy unified `data_ptr()` to SDL3 streaming texture."""
        sdl = self._sdl
        tex_h, tex_w = fb.height, fb.width
        if (
            self._present_buf is None
            or self._present_buf.device != fb.device
            or tuple(self._present_buf.shape) != (tex_h, tex_w, 4)
        ):
            self._present_buf = UnifiedBuffer.empty((tex_h, tex_w, 4), dtype=torch.uint8, device=fb.device)
        rgba8 = fb.to_uint8_view(out_buf=self._present_buf)
        if tex_w != self._tex_width or tex_h != self._tex_height:
            sdl.SDL_DestroyTexture(self._texture)
            self._tex_width = tex_w
            self._tex_height = tex_h
            self.fb_width = tex_w
            self.fb_height = tex_h
            self._texture = sdl.SDL_CreateTexture(
                self._renderer,
                sdl.SDL_PIXELFORMAT_RGBA32,
                sdl.SDL_TEXTUREACCESS_STREAMING,
                self._tex_width,
                self._tex_height,
            )
            self._apply_logical_presentation(self._tex_width, self._tex_height)
        elif self.resized:
            self._apply_logical_presentation(tex_w, tex_h)

        pitch = self._tex_width * 4
        sdl.SDL_UpdateTexture(self._texture, None, ctypes.c_void_p(rgba8.data_ptr()), pitch)
        sdl.SDL_RenderClear(self._renderer)
        sdl.SDL_RenderTexture(self._renderer, self._texture, None, None)
        sdl.SDL_RenderPresent(self._renderer)

        if hud_suffix:
            self.set_hud_title(hud_suffix)

    def run_loop(
        self,
        render_fn: Callable[[float, OrbitController, int], Framebuffer],
        max_seconds: float | None = None,
    ) -> None:
        """Run an interactive real-time render loop until closed or `max_seconds` elapses."""
        t_start = time.perf_counter()
        t_prev = t_start
        sim_time = 0.0
        fps_ema = 0.0

        try:
            while self.poll_events():
                now = time.perf_counter()
                dt = now - t_prev
                t_prev = now
                if not self.paused:
                    sim_time += dt

                fb = render_fn(sim_time, self.orbit, self.mode_index)
                self.present(fb)
                # Measure FPS *after* present() so MPS->CPU transfer & GPU sync are included honestly.
                t_done = time.perf_counter()
                inst_fps = 1.0 / max(t_done - now, 1e-6)
                fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)
                self.set_hud_title(
                    f"{fb.device.type.upper()} | {self.fb_width}x{self.fb_height} | {fps_ema:5.1f} FPS"
                )
                if max_seconds is not None and (t_done - t_start) >= max_seconds:
                    break
        finally:
            self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            sdl = self._sdl
            if getattr(self, "_texture", None):
                sdl.SDL_DestroyTexture(self._texture)
            if getattr(self, "_renderer", None):
                sdl.SDL_DestroyRenderer(self._renderer)
            if getattr(self, "_window", None):
                sdl.SDL_DestroyWindow(self._window)
            sdl.SDL_Quit()


class VideoRecorder:
    """Zero-temp-file FFmpeg pipe encoder for saving rendered Framebuffers to MP4."""

    def __init__(self, output_path: str | Path, width: int, height: int, fps: int = 30) -> None:
        ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        if not Path(ffmpeg_bin).exists():
            raise RuntimeError("ffmpeg binary not found; install ffmpeg to record MP4 animations.")

        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height

        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-nostats",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            str(self.output_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self._frame_buf: UnifiedBuffer | None = None

    def write_frame(self, fb: Framebuffer, gamma: float | None = None) -> None:
        if (
            self._frame_buf is None
            or self._frame_buf.device != fb.device
            or tuple(self._frame_buf.shape) != (fb.height, fb.width, 4)
        ):
            self._frame_buf = UnifiedBuffer.empty((fb.height, fb.width, 4), dtype=torch.uint8, device=fb.device)
        rgba8 = fb.to_uint8_view(gamma=gamma, out_buf=self._frame_buf)
        assert rgba8.shape[1] == self.width and rgba8.shape[0] == self.height
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(memoryview(rgba8.numpy()))
        except BrokenPipeError as exc:
            _, stderr = self._proc.communicate()
            err_msg = stderr.decode("utf-8", errors="replace") if stderr else "Broken pipe"
            raise RuntimeError(f"FFmpeg encoding failed: {err_msg}") from exc

    def close(self) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
            self._proc.stdin = None
        _, stderr = self._proc.communicate()
        if self._proc.returncode != 0:
            err_msg = stderr.decode("utf-8", errors="replace") if stderr else "Unknown ffmpeg error"
            raise RuntimeError(f"FFmpeg encoding failed: {err_msg}")

    def __enter__(self) -> VideoRecorder:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
