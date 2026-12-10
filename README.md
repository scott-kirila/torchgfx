# TorchGFX

![TorchGFX Sponza Atrium: Real-Time PBR + GI + TAA vs. 256-SPP BVH Path Tracer](assets/sponza_comparison.jpg)

## Fit a Gaussian splat from photographs

![LINEMOD duck Gaussian splat comparison](assets/duck_fit_comparison.png)

From the project root, run:

```bash
uv run python -m torchgfx.fit_splats
```

The command fits 900 Gaussians to 30 bundled photographs of a rubber duck, writes `outputs/fitted_duck.ply`, and opens the native viewer. Three additional photographs are reserved for comparison. The capture is local, so fitting with the project environment installed works offline (`.venv/bin/python -m torchgfx.fit_splats`). [Capture credits and license](torchgfx/data/linemod_duck/ATTRIBUTION.md)

- **Compare (C)** shows a held-out photo and the exported cloud from its calibrated camera. Click the arrows or press **← / →** to switch photos. **Space** toggles the initial and fitted cloud. The score is sRGB PSNR over foreground pixels in the selected photo.
- **Orbit (O)** lets you drag to rotate the fitted cloud and scroll to zoom. **C** restores the matched camera.
- **Export PLY (E)** saves the fitted cloud again. Choose a destination with `--output path/to/cloud.ply`. **Esc** closes the viewer.

The fitter initializes positions from the intersection of training silhouettes. PyTorch autograd and Adam then fit position, scale, rotation, opacity and view-dependent color against the training RGB and masks. The viewer reloads the exported Inria-format PLY.

For headless use, add `--no-viewer` to fit, export, and print initial and final scores for every held-out view. To use another object capture, pass `--capture path/to/capture.json`. Follow the [bundled manifest](torchgfx/data/linemod_duck/capture.json) with masked RGBA photos, explicit `train` and `heldout` splits, and centered pinhole cameras. Each frame specifies its eye and vertical field of view in degrees. Optional `target` and `up` default to the origin and +Y. Normalize the object to fit inside the world-space box `[-1, 1]³`.

### Fit a full COLMAP scene and make a film

![Western Pacific 713 Tanks and Temples Train Gaussian splat vs. held-out photo](assets/western_pacific_713_wipe.jpg)

The locomotive example uses the **Train** capture from *Tanks and Temples* (Knapitsch, Park, Zhou, and Koltun, 2017) and the undistorted COLMAP preparation published with *3D Gaussian Splatting* (Kerbl et al., 2023). Extract the `tandt/train` directory from the authors' T&T+DB archive into `outputs/`. The capture is available under the dataset's non-commercial terms. [Original dataset and terms](https://www.tanksandtemples.org/download/) · [COLMAP archive](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip)

```bash
.venv/bin/python -m torchgfx.fit_splats --colmap outputs/tandt/train \
  --steps 4200 --width 896 --output outputs/western_pacific_713.ply \
  --clip outputs/western_pacific_713.mp4 \
  --shots 00120.jpg 00128.jpg 00136.jpg 00144.jpg 00151.jpg 00157.jpg 00163.jpg 00168.jpg 00297.jpg
```

This command fits the scene, writes an Inria-format PLY, encodes the MP4 with FFmpeg and opens the photo comparison viewer. Pass `--no-viewer` for a headless run. The MP4 shows actual saved optimizer states at a fixed camera, a continuous flight through the final cloud, and a matched-camera wipe to the reserved photo. The displayed score covers the entire uncaptioned frame in sRGB at the clip resolution. To recut the film without retraining, run `python -m torchgfx.splat_film CHECKPOINT_DIRECTORY OUTPUT.mp4 --shots ...`.

For your own capture, point `--colmap` at a directory containing `images/` and an undistorted binary reconstruction in `sparse/0/` or `sparse/`. **PINHOLE** and **SIMPLE_PINHOLE** intrinsics, quaternion poses and original COLMAP world coordinates are preserved. For distorted cameras, preprocess the capture with COLMAP's image undistorter. Camera names in `--shots` follow the registered image names and the final camera must be held out. Omitting `--shots` picks a path automatically.

Every eighth registered image in filename order is held out of color initialization, optimization, and density control. The published camera poses and sparse geometry come from the shared COLMAP reconstruction. Seed colors use tracks in at least two training photos. A distant shell initialized from training views fills directions such as the sky where feature triangulation is sparse. Adam fits the Gaussian parameters, and screen-space gradients drive splitting, cloning and pruning. Metal uses a differentiable tiled RGB compositor; the portable PyTorch training path samples calibrated image crops. The final PLY includes the distant Gaussians. The checkpoint directory records the camera split, training settings and saved steps.

## Fit a game material in two renderers

![Western Pacific 713 relief plate comparison: path-traced reference, conventional bake, Mitsuba fit, and TorchGFX fit](assets/plate_comparison.jpg)

The Western Pacific 713 example compares a conventional UV bake with two materials optimized from that same bake. The source is a procedural enamel-and-brass relief with 165,888 triangles. All three exported GLBs have two triangles and three 192 × 108 textures (base color, tangent-space normal, packed occlusion/roughness/metallic).

From the repository root, with FFmpeg on your path and a Mitsuba Metal, CUDA, or LLVM backend available, run the comparison and then open the finished assets:

```bash
uv run --with mitsuba==3.9.1 python examples/07_plate_comparison.py
uv run --with mitsuba==3.9.1 python examples/07_plate_comparison.py --view
```

Drag in the viewer to change the light direction. Press **1** for the bake, **2** for Mitsuba, **3** for TorchGFX, or **Esc** to close. The first command also writes the light sweep (`outputs/plate/comparison.mp4`), the three GLBs (`outputs/plate/`), and per-view measurements (`outputs/plate/results.json`). To keep a separate run, pass `--output PATH` to both commands.

Mitsuba path traces the detailed relief for 12 training camera/light pairs at 256 samples per pixel. The conventional bake projects its surface normals onto the flat plate and area-filters the material maps. Both optimizers start from identical float textures and use the same foreground mask, log-linear RGB loss, camera order, and 192 Adam updates. Mitsuba differentiates through its path tracer at 16 samples per pixel. TorchGFX differentiates through its raster PBR shader. After fitting, the script reloads the 8-bit GLBs and compares all three assets with reference images from eight new camera/light pairs in **both** renderers. The clip's comparison panels and viewer use TorchGFX for the game assets.

| Exported plate | Mean PSNR in TorchGFX | Mean PSNR in Mitsuba |
| --- | ---: | ---: |
| Conventional bake | 26.83 dB | 27.17 dB |
| Mitsuba fit | 27.54 dB | **28.62 dB** |
| TorchGFX fit | **27.83 dB** | 27.86 dB |

These are measurements for the supplied plate on Apple Silicon. Each score averages eight per-view scores over the projected low-poly silhouette after identical Reinhard tone mapping and sRGB encoding. The JSON also records synchronized median frame times for the high-detail mesh and each GLB in the TorchGFX rasterizer at 320 × 180.

## Graphics API

A PyTorch-native GPU graphics API (`mps`, `cuda`, `cpu`) inspired by WebGPU and modern Render Graphs. It brings together:

- **Physically based rendering** (`PBRPipeline`): Cook-Torrance GGX, Split-Sum IBL and multi-scatter energy compensation, plus punctual `PointLight`/`SpotLight` lights.
- **Screen-space deferred GI**: `GTAO`, `SSR`, volumetric shadow-mapped god-rays, Halton-jittered `TAAPass` (5-tap Catmull–Rom + FidelityFX `CAS`), and `FXAA` fallback.
- **Progressive multi-bounce path tracing**: TLAS/BLAS `BVH` with Power-Heuristic MIS and Snell dielectric glass.
- **JIT-compiled Metal (MSL) rasterization**: a prefix-sum tile-binned Visibility Buffer with homogeneous near-plane clipping.
- **SDF raymarching**: single-dispatch Metal and active-compacted sphere tracing.
- **Shadow mapping**: camera-fitted, texel-snapped 9-tap PCF shadows.
- **3D Gaussian Splatting**: trainable splats (SH degrees 0–3, `GaussianTrainer` densify/prune, `.ply` I/O).
- **Asset I/O**: glTF 2.0 (`.glb`/`.gltf`) and Radiance `.hdr` loading.
- **A unified `Scene` container.**
- **End-to-end differentiable rendering** (`.backward()`).
- **Native SDL3 presentation**: HiDPI and resize-aware Metal swapchain output.

Every pipeline shares one `[0.0, 1.0]` NDC-depth `Framebuffer`.

**Version `0.4.0`.**

---

## Core Feature Set

- **Unified Scene, Lights & Cache Registry (`torchgfx.scene`)** *(new in 0.4)*
  - `Scene(instances, point_lights, spot_lights, directional_light, env, splats)` with `SceneInstance(mesh, transform, material, name)`. Accepts plain `(mesh, model, material)` tuples and provides `.to_render_tuples()`, `.shadow_casters()` and `.to(device)`.
  - `PointLight(position, color, intensity, range)` and `SpotLight(position, direction, color, intensity, range, inner_cone_deg, outer_cone_deg)`. `PBRPipeline.render_scene(..., point_lights=, spot_lights=)` consumes them on both Metal and PyTorch, for up to 32 lights with Karis windowed inverse-square falloff and glTF spot cones.
  - `clear_caches()` runs every registered cleaner (`register_cache_cleaner(fn)`) and also each module's own cleaner: `clear_metal_caches`, `clear_pbr_caches`, `clear_gi_caches`, `clear_shadow_caches`, `clear_pathtracer_caches` and `clear_splat_caches`.
- **Physically Based Rendering & Procedural PBR Materials (`torchgfx.pbr`)**
  - `PBRMaterial`, `PBRTextures` (`travertine_stone`, `veined_marble`, `brushed_metal`, `woven_fabric`), `compute_tangents`, `EnvironmentIBL` (`sunlit_sky`, `from_equirect`), `GBuffer`, `PBRPipeline` (+ `render_batch` -> `(B, H, W, 4)`).
  - Lighting model: Fdez-Agüera multi-scatter GGX (energy is about 1.00 in a white-furnace test at roughness 0.85). Mip LOD is trilinear, driven by analytic screen-space `dFdx`/`dFdy` derivatives with configurable `mip_bias` (e.g. `mip_bias=-0.55` under temporal supersampling). Texture repeat is seamless modulo wrapping. Glass uses physical Snell `1/cos(theta_t)` Beer–Lambert absorption.
  - Dual backends: a differentiable PyTorch autograd path (inverse `albedo`/`normal`/`ORM` recovery), and a zero-sync JIT Metal pipeline.
- **Screen-Space Deferred GI, TAA & Post-FX (`torchgfx.gi_post`)**
  - `DeferredGIPipeline` chains these passes: `GTAOPass`, `SSRPass`, `VolumetricFogPass`, `BloomPass`, `ACESTonemapPass` (optional exact piecewise sRGB), `VignettePass`, and mutually exclusive `TAAPass` (when enabled) or `FXAAPass` (spatial fallback when TAA is disabled, never stacking FXAA blur on top of TAA).
  - GTAO uses an energy-conserving cosine-weighted horizon integral. SSR replaces IBL specular instead of adding to it. Unshadowed sun fog stays lit. Orthographic cameras get parallel view vectors.
  - **`TAAPass(alpha=0.10, variance_gamma=1.25, sharpen=0.32)`** provides the 8-sample Halton `(2, 3)` sequence via `halton_jitter(frame, W, H)` and `apply_projection_jitter(proj, jitter)`. It reprojects **unjittered** pixel centers with `3x3`-cross closest-depth dilation (`0.0` stationary history drift -> zero recursive resampling blur), samples moving history via Jimenez 5-tap Catmull–Rom bicubic interpolation (direct exact fetch when stationary), clamps to a `3x3` YCoCg variance box with Blackman–Harris subpixel weighting, and applies an AMD FidelityFX 5-tap Contrast-Adaptive Sharpening (`CAS`) pass on the resolved output while keeping `_history_color` unsharpened. Pass the **unjittered** camera together with `jitter=` (see `JitteredCamera` in `examples/06_sponza_atrium.py`).
- **TLAS/BLAS BVH & Unbiased Multi-Bounce Path Tracer (`torchgfx.pathtracer`)**
  - `BVH` (`build` ≈ 52 ms for 25,160 tris; `update_dynamic` refits on the GPU in about 0.23 ms and returns `self`) and `PathTracerPipeline`. Features:
    - Power-Heuristic MIS between sun-cone NEE and 2D CDF importance sampling of HDR environment maps.
    - Turquin multi-scatter GGX.
    - A stochastic dielectric/opaque mixture with `0 < transmission < 1`.
    - Rough microfacet transmission.
    - Planar `z_ndc` depth AOVs.
    - Mirrored-instance (`det < 0`) normal handling.
    - Automatic reset when the camera, sun, env, transforms or materials change.
    - An A-Trous denoiser that decays as `1/sqrt(SPP)` down to exactly `0`.
- **Trainable 3D Gaussian Splatting (`torchgfx.splat`)**
  - `GaussianCloud` stores SH degrees 0–3, evaluated in the cloud's local frame. Also included:
    - `SplatPipeline` with Metal 3-stage zero-sync prefix-sum tile binning and optional differentiable expected depth.
    - Exact orthographic EWA Jacobian.
    - `GaussianCloud.save_ply` / `load_ply`, using the standard Inria binary 3DGS schema.
    - **`GaussianTrainer`**: Adam optimization with `densify_and_clone`, `densify_and_split`, `prune` and `reset_opacity`.
- **Asset I/O (`torchgfx.io_gltf`)** *(new)*
  - `load_gltf` / `load_glb` / `write_glb`:
    - Containers: binary GLB v2 and `.gltf` with external or base64 buffers. Accessors may be strided or sparse.
    - Scene graph: node `matrix` transforms or TRS hierarchies.
    - Texture coordinates: the `1 - v` UV convention.
    - Materials: an sRGB `baseColorTexture`, linear `normal`/`ORM` maps, and the transmission/IOR/emissive extensions. Each loads into a `PBRMaterial`.
  - `parse_rgbe_hdr` / `write_rgbe_hdr` (RLE and flat Radiance `.hdr` files) and `load_hdr_environment(path) -> EnvironmentIBL`.
- **Rasterizer, Shadows & SDF (`torchgfx.metal_kernels`, `rasterizer`, `shadows`, `raymarch`)**
  - The Metal rasterizer uses 3-stage prefix-sum tile binning (`count -> exclusive scan -> scatter`). It also performs register-resident homogeneous near-plane clipping. Standing on a 200x200 floor now gives about 0.5 screen coverage instead of 0. `vis_tri_id` is preserved across multi-draw calls.
  - `RasterPipeline(antialias=True)` gives Metal-speed `.backward()` through an `autograd.Function` with silhouette AA. `render_batch` is also available.
  - Shadows: `ShadowMapPass` and 9-tap PCF, with world-space-consistent bias. **`DirectionalShadowLight.fit_to_camera(camera, light_dir, max_distance, resolution, margin)`** computes a rotation-invariant bounding sphere, then snaps it to the light-space texel grid so shadows do not crawl.
- **Core Math & Resources (`torchgfx.math3d`, `torchgfx.resources`, `torchgfx.shader`)**
  - WebGPU/Metal right-handed conventions, `[0, 1]` NDC depth, `Camera.linearize_depth`, `Camera.is_ortho`. The `Camera.vp` cache is GC-safe and tracks `_version`, so in-place edits such as `fov_y.fill_()` are picked up. Non-grad `4x4` fast paths keep full autograd when `requires_grad=True`.
  - *(new)* `clip_triangles_homogeneous(clip_pos, faces, varyings)`: differentiable Sutherland–Hodgman clipping against `z_clip >= 0`.
  - *(new)* `cofactor_normal_matrix(model)`: singular-safe and reflection-correct (`det_sign · cofactor`).
  - `look_at` falls back to a safe up vector when `up` is collinear with the view direction (top-down cameras).
  - *(new)* `srgb_to_linear` / `linear_to_srgb`: exact IEC 61966-2-1, NaN-free gradients at 0.
  - `Texture2D.from_file(..., is_data=, flip_green=)`, cached mipmaps, and a seamless `sample2d(wrap="repeat")` (circular 1-texel padding).
  - `Mesh` geometry fixes:
    - `Mesh.revision` / `bump_revision()` give cache keys that never collide.
    - `uv_sphere` now has outward CCW winding, with no degenerate triangles at the poles.
    - The OBJ loader resolves negative `vt`/`vn` indices.
  - `Shader.metal_shader_type()`. Scalar Tensor uniforms (`alpha`, `shininess`, ...) stay differentiable.
- **Procedural 25,160-Triangle Sponza Roman Atrium (`torchgfx.atrium`)**: `AtriumGeometry` / `build_sponza_atrium`. The octagonal plinth facets use flat-shaded normals, and the column seams are welded.
- **Presentation (`torchgfx.display`)**: `SDL3Window` handles `SDL_EVENT_WINDOW_RESIZED`/`PIXEL_SIZE_CHANGED` and queries HiDPI sizes via `SDL_GetWindowSizeInPixels`. It resizes the framebuffer dynamically and letterboxes the logical presentation. Its FPS figure includes `present()`. `VideoRecorder` pads odd dimensions to even ones and avoids FFmpeg stderr deadlocks.

### New 0.4 API at a glance

```python
import torchgfx as gfx

scene = gfx.Scene(
    instances=[(mesh, gfx.translate((0, 1, 0)), material)],
    point_lights=[gfx.PointLight(position=(4.0, 1.8, 0.0), color=(1.0, 0.6, 0.28), intensity=0.85, range=4.2)],
    spot_lights=[gfx.SpotLight(position=(0, 4, 0), direction=(0, -1, 0))],
)
gbuf = gfx.PBRPipeline().render_scene(W, H, camera, scene.to_render_tuples(), env,
                                      point_lights=scene.point_lights, spot_lights=scene.spot_lights,
                                      mip_bias=-0.55)

sun = gfx.DirectionalShadowLight.fit_to_camera(camera, light_dir=(0.42, 0.76, 0.5), max_distance=12.0, resolution=1024)
taa = gfx.TAAPass(alpha=0.12, sharpen=0.32)
jitter = gfx.TAAPass.halton_jitter(frame_idx, W, H)          # rasterize with the jittered projection,
fb = taa(fb, camera, jitter=jitter)                             # resolve + CAS with the unjittered camera

instances = gfx.load_gltf("asset.glb", device="mps")            # [(Mesh, model_4x4, PBRMaterial), ...]
env = gfx.load_hdr_environment("studio.hdr", device="mps")      # EnvironmentIBL
cloud = gfx.GaussianCloud.load_ply("scene.ply", trainable=True, device="mps")
trainer = gfx.GaussianTrainer(cloud)                            # densify/prune + Adam (needs trainable=True)
gfx.clear_caches()                                              # drop every module-level GPU cache
```

---

## Quick Start & Showcases (`01`–`06`)

```bash
# Full unit / Metal parity / PBR / GI+TAA / glTF+HDR / BVH path tracer / 3DGS / core-fix / autograd suite
.venv/bin/pytest -v

# 01. Hybrid SDF Raymarching + Triangle Mesh Rasterization + Conv2d Bloom
#     -> outputs/hybrid_hero.png, outputs/hybrid_scene.mp4
.venv/bin/python examples/01_hybrid_scene.py

# 02. Differentiable Rendering (.backward()): joint 3D pose + NeuralMaterialShader MLP optimization
#     -> outputs/inverse_render_progress.png, outputs/inverse_optimization.mp4
.venv/bin/python examples/02_inverse_render.py

# 03. Live Interactive SDL3 + Metal Viewer (opens Mode [7] at crisp 960x600; modes 1..8, +/- scale, M/T/N toggles)
.venv/bin/python examples/03_live_viewer.py
.venv/bin/python examples/03_live_viewer.py --bench-seconds 3 [--bench-orbit]   # per-mode FPS table

# 04. Hybrid 1024x1024 9-Tap PCF Shadow Mapping (triangle meshes + carved CSG SDF sculpture)
#     -> outputs/shadows_hero.png, outputs/shadows_scene.mp4
.venv/bin/python examples/04_shadow_mapping.py

# 05. 3D Gaussian Splatting: Part A hybrid 2,500-splat nebula + meshes & Part B GaussianTrainer inverse 3DGS
#     -> outputs/splats_hero.png, outputs/splats_turntable.mp4, outputs/splats_inverse.png, outputs/splats_inverse.ply
.venv/bin/python examples/05_gaussian_splatting.py

# 06. 25,160-Triangle Sponza Roman Atrium: Real-Time PBR + 12 torch PointLights + fitted shadows + TAA,
#     256-SPP TLAS/BLAS BVH Path Tracer & Inverse PBR
#     -> outputs/sponza_realtime_hero.png, outputs/sponza_realtime.mp4,
#        outputs/sponza_pathtraced_hero.png, outputs/sponza_comparison.png, outputs/sponza_inverse_pbr.png
.venv/bin/python examples/06_sponza_atrium.py --device mps   # flags: --no-taa --no-torches --fixed-shadows
```

---

## Live Viewer Controls (`examples/03_live_viewer.py`)

The viewer opens directly into **`[7]` Sponza Atrium Real-Time PBR** at crisp **`960x600` (`--scale 1.0`, `576k` pixels — `3.3x` higher pixel density than `520x338`)**: 12 flickering torch `PointLight`s, camera-fitted shadows, `-0.55` mip LOD bias, and Halton-jittered `TAAPass` + `CAS`. Mode `[8]` automatically caps its initial internal scale via `--pt-scale 0.55` (`528x330`) so live 4-bounce path tracing runs at **35+ FPS** while Modes `[1]`–`[7]` run at full `960x600` at **70–185+ FPS**. The Sponza modes (`[7]`–`[8]`) and the object showcases (`[1]`–`[6]`) each keep their own orbit camera.

The SDL3 title HUD shows:
- the active pipeline
- `METAL:ON/OFF`
- `TAA:ON/OFF` (Mode `[7]`)
- live `SPP` and `DENOISE:ON/OFF` (Mode `[8]`)
- device, internal resolution and FPS

Resizing the window or stepping resolution scale live with **`=`/`+`** and **`-`** updates the internal framebuffer, camera aspect, TAA history and path-tracer accumulation.

| Input | Action |
| :--- | :--- |
| **Left Mouse Drag** | Orbit the camera (auto-resets Mode `[8]` to `1 SPP` while dragging) |
| **Mouse Wheel** | Zoom in / out |
| **Window edge drag** | Resize. The framebuffer follows the new size (HiDPI-aware, letterboxed) and TAA/PT history resets |
| **`=` / `+`** | Step internal render scale **up** across `(0.5, 0.65, 0.85, 1.0, 1.25, 1.5, 2.0)` (up to native Retina `1920x1200`) |
| **`-`** | Step internal render scale **down** across `(0.5, 0.65, 0.85, 1.0, 1.25, 1.5, 2.0)` and reset TAA/PT history |
| **`1`** | **Hybrid** (Metal `RayPipeline` SDF + Metal `RasterPipeline` meshes + fused Metal Bloom & ACES) |
| **`2`** | **Rasterizer Only** (Metal prefix-sum tile-binned Visibility Buffer + deferred Blinn-Phong) |
| **`3`** | **Raymarcher Only** (single-dispatch Metal CSG SDF sphere tracing + soft shadows & AO) |
| **`4`** | **Linearized Eye-Space Depth** visualizer |
| **`5`** | **Shadow Mapping** (Metal `ShadowMapPass`, hybrid mesh + SDF casters, 9-tap PCF) |
| **`6`** | **3D Gaussian Splatting** (Metal `SplatPipeline`, 2,500-splat HDR nebula + mesh depth occlusion) |
| **`7` *(Default)*** | **Sponza Real-Time PBR**: 25,160 tris, GGX + IBL (`-0.55` mip bias), 12 torch `PointLight`s, fitted shadows, GTAO, SSR, God-Rays, TAA+CAS (`FXAA` when TAA off) |
| **`8`** | **Sponza Live Progressive BVH Path Tracer**: TLAS/BLAS, 4 bounces, MIS, Snell glass. Accumulates `1 -> 512+ SPP` |
| **`M`** | Toggle the **Metal MSL kernels** `ON` / `OFF` live (`gfx.metal_enabled`) |
| **`T`** | Toggle **Temporal Anti-Aliasing + CAS** (`TAAPass`, Halton-jittered) `ON` / `OFF` live (`TAA:ON/OFF`; falls back to `FXAA` when `OFF`) |
| **`N`** | Toggle the **A-Trous wavelet denoiser** `ON` / `OFF` live in Mode `[8]` (`DENOISE:ON/OFF`) |
| **`Space`** | Pause / resume animation |
| **`Esc`** | Quit |

Other flags: `--width W --height H`, `--scale S`, `--pt-scale S`, `--mode N`, `--no-metal`, `--no-taa`, `--no-denoise`, `--cycle-modes --seconds S` (smoke test), and `--bench-seconds S [--bench-orbit]`.

---

## Apple Silicon Metal (`mps`) Benchmarks

All numbers are on Apple Silicon (MPS). Timings are GPU-synced with `torch.mps.synchronize()`.

### 8-Mode Live Viewer (`03_live_viewer.py --bench-seconds 0.8`, `960x600 @ scale 1.0`, Mode `[8]` at `528x330`)

**Render FPS** is GPU-synced render time. The window's `present()` is paced by the macOS compositor at 60 Hz.

| Mode | Pipeline Workload | Static camera (`960x600`) | Orbiting camera (`--bench-orbit`) |
| :--- | :--- | :--- | :--- |
| **`[1]` Hybrid (SDF+Raster+Bloom)** | 72-step SDF + 3 meshes + Bloom/ACES/Vignette | **`73.4 FPS`** (`13.6 ms`) | `57.2 FPS` |
| **`[2]` Rasterizer Only** | 3 textured Blinn-Phong meshes + Bloom/ACES | **`187.7 FPS`** (`5.3 ms`) | `104.5 FPS` |
| **`[3]` Raymarcher Only** | Twisted CSG box + 3 metaballs + soft shadow/AO | **`109.7 FPS`** (`9.1 ms`) | `80.6 FPS` |
| **`[4]` Linearized Depth** | Hybrid SDF + 3 meshes + depth colormap | **`77.7 FPS`** (`12.9 ms`) | `67.0 FPS` |
| **`[5]` 9-Tap PCF Shadows** | `512²` hybrid mesh+SDF shadow map + PCF | **`82.9 FPS`** (`12.1 ms`) | `68.3 FPS` |
| **`[6]` 3D Gaussian Splats** | 2,500 SH 3DGS + 2 meshes + Bloom/ACES | **`119.0 FPS`** (`8.4 ms`) | `81.9 FPS` |
| **`[7]` Sponza Real-Time PBR** | 25,160 tris + 12 torch `PointLight`s + fitted `512²` PCF + GGX/IBL (`-0.55` mip bias) + GTAO + SSR + God-Rays + TAA+CAS | **`73.8 FPS`** (`13.6 ms`) | `53.1 FPS` |
| **`[8]` Sponza BVH Path Tracer** | TLAS/BLAS (`528x330`), `1 SPP/frame`, 4 bounces + MIS + Snell glass + A-Trous | **`36.0 FPS`** (`27.7 ms`) | `36.4 FPS` (reset each frame) |

> Mode `[7]` was **50–58 FPS before 0.4**, even without torches or TAA. Two changes brought it to ~100 FPS:
> - Atrium animation transforms are now built on the CPU and uploaded in a single copy, replacing about 26 tiny host-to-MPS uploads per frame.
> - The viewer reuses its `Camera` while the orbit is stationary.
>
> The fitted shadow frustum uses a 12% guard band, so its static casters are re-rasterized only after the frustum has drifted far enough.

### Additional Kernel & Showcase Benchmarks

| Workload | Resolution | Metal MSL / MPS Speed | Notes |
| :--- | :--- | :--- | :--- |
| **`PBRPipeline`** (31,938 tris incl. near-clipped 200x200 floor, mips, `PointLight` + `SpotLight`) | `520x338` | **`2.14 ms` (`466.9 FPS`)** | Prefix-sum tile binning + homogeneous near-plane clipping |
| **`DeferredGIPipeline + TAAPass (CAS)`** | `520x338` | **`2.90 ms` (`345+ FPS`)** | `TAAPass + CAS` `< 0.25 ms` (FXAA bypassed when TAA active) |
| **Sponza Real-Time Hero (`06` Part A)** | `640x420` + `1024²` fitted shadow | **`8.2 ms` (`120+ FPS`)** | Sun + 12 torches + `-0.55` mip bias + GTAO + SSR + God-Rays + TAA + CAS (hero accumulates 8 Halton TAA frames) |
| **Sponza 256-SPP Path-Traced Hero (`06` Part B)** | `640x420` (`256 SPP`) | **`10.64 s` total** | TLAS/BLAS + MIS sun/sky + banner GI bleed + Snell glass + A-Trous |
| **Sponza Interactive Path Tracer** | `520x338`, 1 SPP/frame | **`33.1 FPS`** (`30.25 ms`) | `BVH.build` `52.5 ms`, `update_dynamic` `0.229 ms` |
| **Standalone `SplatPipeline`** (2,500 3DGS) | `520x338` | **`1.02 ms` (`982.1 FPS`)** | Metal vs PyTorch `max_diff = 4.7e-5` |
| **Hybrid Splat Scene (`05` Part A)** | `640x420` | **`5.76 ms` (`173.5 FPS`)** | Raster meshes + 3DGS + Bloom/ACES/Vignette |
| **`GaussianTrainer` Inverse 3DGS (`05` Part B)** | `192x192` | 180 Adam steps | `7.9 dB -> 24.3 dB -> 31.4 dB` PSNR with densify/prune (1,033 Gaussians) |
| **Hybrid Shadow Showcase (`04`)** | `640x420` + `1024²` | **`18.8 ms/frame`** incl. FFmpeg | Hybrid mesh + SDF casters, 9-tap PCF |
