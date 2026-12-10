# TorchGFX

An experimental PyTorch-native graphics API (`mps`, `cuda`, `cpu`) with WebGPU-style render passes, JIT-compiled Metal kernels, differentiable rendering (`.backward()`), and a native SDL3 viewer.

![Sponza Atrium: Real-Time PBR + GI + TAA vs. 256-SPP BVH Path Tracer](assets/sponza_comparison.jpg)

## Quick start

Requires Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/). On Apple Silicon, Metal (`mps`) is used automatically.

```bash
uv sync
uv run python examples/03_live_viewer.py
```

Run the test suite:

```bash
uv run pytest
```

## Examples

### Interactive 8-mode viewer

```bash
uv run python examples/03_live_viewer.py
```

Opens directly into the Sponza atrium (real-time PBR + 12 torches + GTAO + SSR + volumetric fog + TAA, ~70 FPS at `960×600` on Apple Silicon).

- **`1`–`8`**: Switch scenes (hybrid SDF+raster, rasterizer, raymarcher, depth, PCF shadows, 3D Gaussian splats, Sponza PBR, Sponza live BVH path tracer)
- **Drag / Scroll**: Orbit and zoom
- **`M` / `T` / `N`**: Toggle Metal kernels, TAA, and path-tracer denoiser
- **`+` / `-`**: Step internal resolution scale (`0.5x`–`2.0x`)

### 3D Gaussian Splatting from photographs

Fits 900 Gaussians to 30 bundled photos of the [LINEMOD duck](torchgfx/data/linemod_duck/ATTRIBUTION.md) (works offline), exports an Inria-format `.ply`, and opens a photo-comparison viewer (`C` compare, `O` orbit, `Space` initial vs. fitted, `E` export):

```bash
uv run python -m torchgfx.fit_splats
```

![LINEMOD duck Gaussian splat comparison](assets/duck_fit_comparison.png)

It also supports undistorted COLMAP captures. For the *Tanks and Temples* `Train` scene ([dataset](https://www.tanksandtemples.org/download/) · [COLMAP archive](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip), extracted to `outputs/tandt/train`):

```bash
uv run python -m torchgfx.fit_splats --colmap outputs/tandt/train \
  --steps 4200 --width 896 --output outputs/western_pacific_713.ply \
  --clip outputs/western_pacific_713.mp4 \
  --shots 00120.jpg 00128.jpg 00136.jpg 00144.jpg 00151.jpg 00157.jpg 00163.jpg 00168.jpg 00297.jpg
```

![Western Pacific 713 Gaussian splat vs. held-out photo](assets/western_pacific_713_wipe.jpg)

### Differentiable PBR material fitting (TorchGFX vs. Mitsuba)

Compares a conventional UV normal bake against 2-triangle `.glb` materials optimized through Mitsuba's path tracer and through TorchGFX's raster PBR shader:

```bash
uv run --with mitsuba==3.9.1 python examples/07_plate_comparison.py
uv run --with mitsuba==3.9.1 python examples/07_plate_comparison.py --view
```

![Western Pacific 713 relief plate comparison](assets/plate_comparison.jpg)

| Exported GLB | Mean PSNR (TorchGFX) | Mean PSNR (Mitsuba) |
| :--- | ---: | ---: |
| Conventional bake | 26.83 dB | 27.17 dB |
| Mitsuba fit | 27.54 dB | **28.62 dB** |
| TorchGFX fit | **27.83 dB** | 27.86 dB |

### Standalone scripts

- `examples/01_hybrid_scene.py` — SDF raymarching + triangle rasterization + bloom
- `examples/02_inverse_render.py` — Differentiable 3D pose + neural material MLP optimization
- `examples/04_shadow_mapping.py` — Hybrid mesh + SDF 9-tap PCF shadow mapping
- `examples/05_gaussian_splatting.py` — Hybrid 3DGS + mesh rendering and inverse splat fitting
- `examples/06_sponza_atrium.py` — Sponza real-time PBR+GI, 256-SPP BVH path tracing, and inverse PBR

## What's inside

All pipelines share one `[0, 1]` NDC-depth `Framebuffer` and run on both Metal (via `torch.mps.compile_shader`) and standard PyTorch:

- **Rasterization & Shadows** (`rasterizer`, `metal_kernels`, `shadows`) — Tile-binned Visibility Buffer, near-plane clipping, silhouette-AA autograd, camera-fitted PCF shadows.
- **PBR & Screen-Space GI** (`pbr`, `gi_post`, `scene`) — Multi-scatter Cook-Torrance GGX, Split-Sum IBL, two-surface ball-lens glass with dispersion, punctual lights, GTAO, SSR, volumetric fog, Halton TAA + CAS.
- **Path Tracing** (`pathtracer`) — TLAS/BLAS SAH BVH with GPU refit, 4-bounce MIS sun/HDR environment sampling, dielectric glass, A-Trous denoiser.
- **3D Gaussian Splatting** (`splat`, `fit_splats`, `colmap`) — SH degrees 0–3, tile-binned Metal splatting, densify/prune trainer, COLMAP loader, and `.ply` I/O.
- **SDFs, Assets & Display** (`raymarch`, `io_gltf`, `display`) — Sphere tracing, glTF/GLB and `.hdr` loaders, HiDPI SDL3 window and FFmpeg video recorder.

## Minimal example

```python
import torchgfx as gfx

device = gfx.default_device()
scene = gfx.Scene(
    instances=[(gfx.Mesh.uv_sphere(device=device), None, gfx.PBRMaterial(metallic=0.9, roughness=0.2))],
    point_lights=[gfx.PointLight(position=(2.0, 2.0, 2.0), intensity=8.0)],
    env=gfx.EnvironmentIBL.sunlit_sky(device=device),
)
cam = gfx.Camera.create(eye=(0.0, 0.5, 2.5), target=(0.0, 0.0, 0.0), aspect=16 / 9, device=device)
gbuf = gfx.PBRPipeline().render_scene(640, 360, cam, scene)
gfx.ACESTonemapPass()(gbuf.to_framebuffer()).save("outputs/sphere.png")
```

## License

MIT — see [LICENSE](LICENSE). The bundled LINEMOD duck capture is CC BY 4.0 (see [ATTRIBUTION.md](torchgfx/data/linemod_duck/ATTRIBUTION.md)).
