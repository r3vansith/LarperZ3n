# AMD RDNA 4 Tuning Guide (`settings.ini` + External PUNKSCALER `OptiScaler.ini`)

This guide documents the validated baseline settings for **AMD RDNA 4** GPUs (tested on RX 9060 XT 16 GB + 6-core Ryzen 5 5600) when running **LarperZ3n** alongside [**PUNKSCALER**](https://github.com/r3vansith/punkscaler) (`winmm.dll`) as a strictly decoupled external plugin.

> **Architecture note:** LarperZ3n (`F10` / `settings.ini`) and PUNKSCALER (`winmm.dll` / `OptiScaler.ini`) are independent projects. PUNKSCALER never intercepts `F10` or rewrites `settings.ini`.

---

## 1. Why `[Spoofing] Dxgi = false` Is Mandatory on RDNA 4

Keep DXGI vendor spoofing **disabled** in `OptiScaler.ini`:

```ini
[Spoofing]
Dxgi = false
```

- LarperZ3n exposes `dlss-rr` natively in `F10` and routes G-buffer guides directly to NGX/OpenRR without needing the application to believe an NVIDIA GPU is present.
- Enabling `Dxgi = true` forces NVIDIA-specific adapter assumptions in DX12/driver code paths that can break AMD-native features (FSR 4, AMD FlipMeter DX12, and RDNA 4 VRAM/barrier heuristics) or trigger fallback loops.

---

## 2. Recommended `OptiScaler.ini` Baseline (RDNA 4 + OpenRR FP8 + FlipMeter DX12)

Only the critical keys that differ from defaults or guard against regressions are listed below:

```ini
[Spoofing]
Dxgi = false

[Upscalers]
Dx12Upscaler = ffx

[OpenRR]
RrBackend = openrr
Fp8 = true
NrBackend = off
AmdGraphicsWait = 0

[Mochizuki]
MochizukiRenoIntensity = auto
MochizukiRenoLocalTone = auto

[FrameGen]
Enabled = true
FGInput = Upscaler
FGOutput = FlipMeter
FGNvngxReplacement = DLSSG-XeFG

[FlipMeter]
InterpolationCount = 3
```

### Why each setting matters
- **`RrBackend = openrr` + `Fp8 = true`**: Uses RDNA 4 native FP8 matrix throughput for Ray Reconstruction (`~6.46 ms` avg per frame in 83-minute validation, 0 fallbacks).
- **`NrBackend = off`**: Prevents conflicting Neural Render passes from fighting OpenRR.
- **`AmdGraphicsWait = 0`**: Avoids unnecessary CPU/GPU stall barriers on RDNA 4 command submission.
- **`MochizukiRenoIntensity = auto` & `MochizukiRenoLocalTone = auto`**: Leaves tonemapping/local-tone adjustments untouched so exposure and night contrast match the native pipeline.
- **`[fakenvapi]` & `[DLSSG]` overrides on `auto`**: Keeps Streamline/NVAPI hooks clean and avoids overriding LarperZ3n's native motion/depth delivery.
- **`FGOutput = FlipMeter` + `FGNvngxReplacement = DLSSG-XeFG`**: Pairs DLSSG→XeFG frame synthesis with AMD FlipMeter DX12 presentation (`InterpolationCount = 3` for up to 4× pacing on high-refresh displays; lower to `1` for 2×).

---

## 3. Recommended `settings.ini` Baseline (`[picture]` & `[untested]`)

### `[picture]`
```ini
[picture]
resolution = 1920x1080      ; or 2560x1440
upscaler = dlss-rr          ; routes to OpenRR FP8 via PUNKSCALER; use fsr if running without PUNKSCALER
upscaler_mode = ultra quality
upscaler_sharpening = off
frame_generation = off      ; let PUNKSCALER FlipMeter handle FG externally
reflex = off
antilag2 = off
sync_interval = 0
borderless = on
nvapi_cvv = off
```

- **`sync_interval = 0` + `borderless = on`**: Required for smooth DXGI Flip-model pacing with both `pacer.rs` (when FG is off) and FlipMeter DX12 (when FG is on).
- **`pacer.rs` auto-bypass**: LarperZ3n's built-in GPU-aware frame pacer (`LARP_GPU_PACER=1`, enabled by default) automatically yields when Frame Generation is active so frames are never double-paced.

### `[untested]` — Key RDNA 4 Ray Tracing & CPU Balance
```ini
[untested]
desired_fps = 30
global_illumination_quality = high
reflection_quality = ultra
local_shadow_quality = ultra
mirror_quality = high
bvh_quality = low
rt_directional_shadows = low
rt_local_shadows = low
rt_dynamic_shadows = off
shadow_long_shadows = off
shadow_particle_shadows = off
lod_scale = 0.75
grass_lod = 0.5
small_cull_threshold = 2
```

- **Why `rt_local_shadows = low` (and `rt_directional_shadows = low`, `rt_dynamic_shadows = off`, `bvh_quality = low`):** Local RT shadows and high BVH rebuilds disproportionately spike GPU frame times and RT-core contention on RDNA 4 in dense night scenes (streetlights + vehicle headlights) with minimal visual gain once OpenRR FP8 denoising is active. Keeping them on `low`/`off` frees frame budget for `global_illumination_quality = high` and `reflection_quality = ultra`.

---

## 4. Useful Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LARP_GPU_PACER` | `1` | Native waitable-swapchain + hybrid QPC frame pacer (auto-bypasses when FG is active). |
| `LARP_SUBMIT_AHEAD` | `1` | Dedicated submit-prep thread for smoother CPU pacing. |
| `LARP_VIEWS_TABLE_TRIM` | `1` | Paged 4096-entry descriptor table with bitset trimming for flat long-session RAM. |
| `LARP_OPT_FEED_UNLOCKED` | `1` | 8-shard lock-free descriptor heap feeder (`#3859`). |
| `LARP_INTERP_HIGH_HALF` | `1` | Fixes `v_interp_p2_f16` signage artifacts. |
| `LARP_FOG_TILE_BOUNDS` | `1` | Fixes sky-colored fog tile rectangles (`#2998`). |
| `LARP_ANISO_16` | `0` | Set to `1` for sharper angled textures/signage under upscalers (`#2910`). |
