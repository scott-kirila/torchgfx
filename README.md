# TorchGFX

A small, experimental PyTorch-native graphics API (`mps`, `cuda`, `cpu`) with JIT-compiled Metal kernels, differentiable rendering (`.backward()`), and an SDL3 live viewer.

![Sponza Atrium: Real-Time PBR + GI + TAA vs. 256-SPP BVH Path Tracer](assets/sponza_comparison.jpg)

## Quick start

```bash
uv sync
uv run python examples/03_live_viewer.py   # interactive 8-mode viewer (press 1-8)
uv run pytest                             # test suite
```

## Demos

### 3D Gaussian Splatting (Tanks & Temples `Train`)

~268k splats trained in 4,200 steps on Apple Silicon (`20.9 dB` held-out PSNR). Click the frame to watch [the full clip](assets/western_pacific_713.mp4):

[![Western Pacific 713 Gaussian splat vs. held-out photo (click for MP4)](assets/western_pacific_713_wipe.jpg)](assets/western_pacific_713.mp4)

```bash
uv run python -m torchgfx.fit_splats --colmap outputs/tandt/train --steps 4200 --width 896 --clip outputs/western_pacific_713.mp4
```

### Differentiable PBR Material Fitting (TorchGFX vs. Mitsuba)

2-triangle `.glb` relief plates optimized through Mitsuba's path tracer (`28.62 dB`) and TorchGFX's raster PBR shader (`27.83 dB`) vs. a conventional UV normal bake (`26.83 dB`):

![Western Pacific 713 relief plate comparison](assets/plate_comparison.jpg)

https://github.com/user-attachments/assets/4ff2e897-28d8-4807-b406-22118705fd03

```bash
uv run --with mitsuba==3.9.1 python examples/07_plate_comparison.py
```

## What's in the box

- **Real-time PBR & GI:** Cook-Torrance GGX, Split-Sum IBL, ball-lens glass + dispersion, punctual lights, GTAO, SSR, volumetric fog, Halton TAA + CAS.
- **Path tracing:** TLAS/BLAS SAH BVH with GPU refit, 4-bounce MIS, dielectric glass, A-Trous denoiser.
- **3D Gaussian Splatting:** SH degrees 0–3, Metal tile binning, densify/prune trainer, COLMAP loader, `.ply` I/O.
- **Core & I/O:** Tile-binned rasterizer, SDF raymarching, PCF shadows, glTF/GLB & `.hdr` loaders, SDL3 viewer.

More standalone scripts live in `examples/` (`01`–`07`).

## License

MIT — see [LICENSE](LICENSE). Bundled LINEMOD duck capture is CC BY 4.0 ([attribution](torchgfx/data/linemod_duck/ATTRIBUTION.md)); *Tanks and Temples* `Train` is subject to the [original dataset terms](https://www.tanksandtemples.org/download/).
