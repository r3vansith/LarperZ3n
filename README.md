# LarperZ3n

[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue.svg)](LICENSE)
[![CI](https://github.com/r3vansith/LarperZ3n/actions/workflows/ci.yml/badge.svg)](https://github.com/r3vansith/LarperZ3n/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/r3vansith/LarperZ3n)](https://github.com/r3vansith/LarperZ3n/releases/latest)

An AMD RDNA 4 & Zen 3-tuned fork of [`larpcity/larp`](https://github.com/larpcity/larp) focused on visual correctness, native RDNA shader & barrier efficiency, ReBAR staging, and low-overhead CPU/I/O throughput on 6-core Ryzen systems — designed to pair cleanly with decoupled **OpenSR / FSR 4** via [**PUNKSCALER**](https://github.com/r3vansith/punkscaler) without DXGI vendor spoofing.

> **License:** GPL-3.0-or-later (see [`LICENSE`](LICENSE)).  
> **Redistribution policy:** This repository contains **source code only**. No proprietary vendor SDKs (DLSS, FSR, XeSS, Streamline) or game assets are bundled or redistributed here.  
> **Mirrors:** [GitHub (`r3vansith/LarperZ3n`)](https://github.com/r3vansith/LarperZ3n) · [git.gtahub.st (`r3vansith/LarperZ3n`)](https://git.gtahub.st/r3vansith/LarperZ3n)

---

## Quick Start (Recommended)

1. Download the latest release (**`v0.4.0`** on GitHub Releases; local milestone **`larperz3n-v0.5.0`** on `larperzen-v0.1.1-alpha` with Ola 15–16, plus **Ola 17A/17B & Fase 2 RT Shadows** active on `feat/ola17-zen3-cpu-rt-water`):
   - **`larperzen-x86-64-v3.exe`** — Universal modern x86-64 build (AVX2 / BMI2 — Intel Haswell+ / AMD Zen+).
   - **`larperzen-znver3.exe`** — Native Zen 3 build (`-C target-cpu=znver3`, AMD Ryzen 5000+).
   - **`SHA256SUMS.txt`** — Verifiable checksums for all release binaries.
2. Pair optionally with [**PUNKSCALER**](https://github.com/r3vansith/punkscaler) (`winmm.dll`) as a strictly decoupled external plugin for **OpenSR / FSR 4**, keeping `[Spoofing] Dxgi = false` in `OptiScaler.ini`.
3. **Shader Cache (`VSH5`):** Updating from `v0.3.0` (`v0.12.0`) triggers **1 controlled shader cache rebuild** (`~25 s` for ~97.7k pipelines on 6C/12T) due to `LARP_AMD_PLAIN_BRANCHES`, entry-block sampler handle caching, and Wave32 RT local shadow fixes.

---

## Verified Benchmarks (AMD RDNA 4 + Zen 3 — `v0.4.0` / `v0.13.0`)

Tested on **AMD Radeon RX 9060 XT 16 GB (RDNA 4 / `gfx1200`)** + **AMD Ryzen 5 5600 (6C/12T Zen 3)** + **32 GB DDR4** + **Windows 11** paired with PUNKSCALER (`winmm.dll`, `Dxgi = false`, OpenSR / FSR 4, **`Normal`** CPU priority, `0` errors, `0` TDRs):

| Scene / Metric | Measured Result |
|---|---|
| **1440p FSR Balanced / Quality** (dense `>=6k draws/frame`) | **`26.9–27.9 FPS` median** (`p10 23.2–24.6`, max `35.0 FPS`, vs `18.9 FPS` pre-Ola 14 baseline) |
| **1080p Native** (dense `>=6k` / mid `3k–6k` draws) | **`31.5–31.7 FPS` dense** / **`37.6–44.7 FPS` mid** (`3.4–4.0 ms` prep) |
| CPU `preparing` (1440p in-world avg / dense) | **`6.9 ms`** avg / **`8.2–8.6 ms`** dense (`card busy` down from `99%` to `79–84%`) |
| VRAM peak (1440p) & ReBAR `GPU_UPLOAD` (`#6738`) | **`12.88 GB` peak** (`-2.3 GB` vs pre-Ola 14 `15.19 GB`), **`182 MB`** ReBAR staging, copies **`0.0–0.1 ms`** |

---

## Key Features & Differences vs. Upstream

### 1. AMD RDNA 4 Shaders, Reticles & Visual Fixes
- **Native RDNA float instructions (`LARP_RDNA_FLOAT=0xf`):** Native `v_fract_f32`, `v_mul_legacy_f32`, `max_min`, and `med3`, lifting the dense-city floor from `21.7–23.7` to **`24.7–29.1 FPS`**.
- **Expanded cone-gating & SCC precision:** `opt/guarded.rs` coverage for `dx.op.sampleGrad` and `Int(_)`/`Half`/`Float`/`Double` selects, plus `#1837` signed scalar overflow SCC fixes (`s_add_i32`, `s_addk_i32`, `s_sub_i32`).
- **RDNA 4 weapon reticles (`RET-B`):** `emit/relay.rs`, `pipeline/host/ret_b.rs`, and `draw/ret_b.rs` with Wave64 support on Wave32-capped hosts and `bundle_run` recycling.
- **Shadow, hair & window fixes:**
  - Night skyscraper window flicker fix (`#5243` / `#3622`, `CS_DistanceWindowEmissivesCulling` Enhanced Barrier).
  - Reverted `#518` auto-TAA override (eliminates grainy facade/palm shadows under FSR/OpenSR/DLSS/XeSS).
  - All 4 `CS_ShadowRenderTiledMiscHair*` shaders added to AMD `LARP_NATIVE_WAVE64` (eliminates blocky hair/fur shadows).
  - Headlight/emissive shimmer fix (`#3834`), `LARP_INTERP_HIGH_HALF=1`, `LARP_FOG_TILE_BOUNDS=1`, `LARP_ANISO_16=1`, `LARP_AMD_GLASS_PREPASS=1`, and `LARP_KILLS_GO_ON=all`.
- **`VSH5` cache, AMD plain branches & sampler caching:** `LARP_AMD_PLAIN_BRANCHES` (default ON on AMD; folds negated-bit branches and fixes direct-sunlight shadow miscompilation), entry-block immediate sampler handle caching, `Rule::WaveWide` for local RT shadow shaders (`0x2620618869072a85`, `0xeb9a057a81d18c42`), 7 retired legacy ray-walking replacement shaders removed, and `LARP_PROMOTE_BINDINGS` now opt-in (**default OFF**) in the binary itself.

### 2. CPU Hot-Path, Streaming, Audio & ReBAR
- **32 MiB ReBAR `GPU_UPLOAD` arenas (`#6738`):** Card-mapped staging on native Windows (capped at 80% VRAM) + `heapfeed/plan.rs` $O(n \log n)$ overlap sweep (`LARP_RESOLVE_UPLOADS`) + fast-path `written()` + off-lock staged view retirement (`#6491`).
- **DirectStorage & I/O streaming:** Sequential `PrefetchVirtualMemory` (`LARP_DSTORAGE_PREFETCH`), direct in-place BCPack cache reads (`LARP_DSTORAGE_HIT_DIRECT`), thundering-herd-free `dstorage::publish()`, buffered read-only opens (`LARP_FILE_BUFFERED`), and 4-way batched AVX2+FMA DSP audio convolver.
- **RT & intra-queue barrier pruning:** Async static BLAS compaction (`LARP_RT_STATIC_COMPACT`), `indirect::SPLIT=4` (4K FinalGather), `BARRIER_DEDUP`, `TEX_DEDUP`, `CROSS_DEDUP`, `RANGE_DEDUP`, `NARROW_SYNC`, `CHAIN_COLLAPSE`, `Read→Read` drop, per-buffer RT `PostCopyBarriers` (`#6757`), and `LARP_SYNC_AFTER_GUARD`.
- **6-core Zen 3 hot-path cuts:** Lock-free `titleviews.rs` seqlock (`#1260`/`#1926`), `SingleSlots` 64, `#[repr(C)] TablePlan` in CL0, flat `SHAPE_PAGES` + 512 64 B `Stripe`s, `Pending::fast_ready`, SSE2 `safecopy` (`<= 1 KiB`), `mimalloc` v3, `LARP_UPLOAD_POOL`, LPT subrender scheduling, `callhook` 16B `rsp` alignment, `LARP_BUFOBJ_WRITE_EARLY`, `xasync` `CallState::retiring` (`#6493`), and `Normal` default process priority.

### 3. Stability & Code Hygiene
- **Race-free readbacks (`dlih 1.4.2`):** `upload_snapshot` seqlock with `Acquire`/`Release` ordering and `resend` flag in `copyback/readbacks.rs` and `shadow.rs`.
- **Pipeline compile watchdog (`iceboerg 4.7.3`):** `HOLD_STUCK = 180s` guard in `pipeline/make.rs` plus `keep_display_on` during controller play.
- **Wave32 AMD visual & shadow fixes (`v0.5.0` / Ola 16 + Ola 17 / Fase 2):**
  - `LARP_SHADER_NONUNIFORM_HELPER=1` (`darner #1118`): marks helper-lane-derived pixel heap handles as `NonUniformResourceIndex`.
  - `#2257` (`v_mbcnt` `< 32` lane mask on 64-lane AMD waves — eliminates horizontal bands on restaurant/building glass), `#3641` (`_g16` / `ds_wrap_rtn_b32`), `#4916` (`half_int_src` inline float bits), and `LARP_D16_BIAS` opt-in (**default `0` / OFF** since Fase 2 to prevent peter-panning and light leaks on thin frames/curtains).
  - **RT local shadows (`#2806` + Wave32 classifiers):** `by_hash/code.rs` shadow-mask atlas fix (`rt_local_shadows = medium+`) paired with Wave32 shadow tile classifiers and `mul_legacy` froxel guards; obsolete HLSL overrides (`eae3498e`, `b8f3f797`, `6697dff1`) retired so native translator + `by_hash/code.rs` take full effect (validated in-game at `110 FPS / 9.1 ms` with FSR 4 + FG ×3, zero curtain light bleed and zero denoiser square artifact).
- **Zen 3 CPU hot-path, anti-stutter, VRAM, RT & Photo Mode (`v0.5.0` Ola 16B + Ola 17A/17B):**
  - Parallel heap-pass view helpers (`LARP_HEAP_PASS_HELPERS`, `heappass.rs`) + `32768` descriptor change log (eliminates weapon-draw stutter in gunfights), single-byte `Seen` table + 2-way 16 KiB L1D cache (`SeenCacheSet`), 8 KiB L1D shape tag cache, batched heap shadow holds, `quick_with_slot` & stand prefetch, Zen 3 AVX2/FMA HLE (`vcruntime`/`crtmath`/`qpc`), 60% VRAM warm-start preload ceiling, in-place TLAS `SwapShown` lifetime guard (`rt.rs`), 32 MiB DirectStorage thread-local scratch + `LARP_STREAMED_DISCARD`, and full-resolution Photo Mode PNGs (`XAppCaptureTakeScreenshot`).
- **Verified build health (`v0.5.0`):** `370/370` `larp-gpu`, `250/250` `larp-shader`, and `214/214` `larp-hle` unit tests passing with **0 compiler warnings across the workspace** (`31.7 FPS` base median, `6.1 ms` prep, `11.75 GB` peak VRAM, `0` `eWarnOutOfVRAM` on RX 9060 XT + Ryzen 5 5600).

---

## Building from Source (Windows / MSVC)

### Prerequisites
- Rust toolchain (stable MSVC)
- Visual Studio Build Tools / Visual Studio with Desktop C++ (`vcvars64.bat`)

### Build Commands
Open a Developer Command Prompt (or call `vcvars64.bat`):

```bat
REM Universal modern x86-64 build (AVX2 / BMI2 - recommended for redistribution)
set RUSTFLAGS=-C target-cpu=x86-64-v3
cargo build --profile znver3 --locked --bin larp

REM Native Zen 3 build (Ryzen 5000+ only)
set RUSTFLAGS=-C target-cpu=znver3
cargo build --profile znver3 --locked --bin larp
```

Run GPU unit tests:
```bat
cargo test -p larp-gpu --lib --locked
```

---

## Recommended RDNA 4 Setup (with PUNKSCALER)

LarperZ3n works standalone or paired with [**PUNKSCALER**](https://github.com/r3vansith/punkscaler) (`winmm.dll`) for **OpenSR / FSR 4**:

- Keep **`[Spoofing] Dxgi = false`** in `OptiScaler.ini` so all AMD hardware workarounds inside LarperZ3n stay active.
- Recommended `OptiScaler.ini` baseline for RDNA 4:
  - `NrBackend = auto`, `AmdGraphicsWait = 0`
  - `MochizukiRenoIntensity = auto`, `MochizukiRenoLocalTone = auto`
  - `[fakenvapi]` and `[DLSSG]` overrides set to `auto` (or `InterpolationCount = 3` for FG ×3)
- Recommended `settings.ini` shadow baseline: `rt_local_shadows = medium`, `local_shadow_quality = medium` (required for the `#2806` shadow-mask atlas path).
- Keep process priority at **`Normal`** (`LARP_OPT_RECORD_PRIORITY=1`, `LARP_STORAGE_PRIORITY=normal`).

---

## Credits & Upstream Projects
- [`larpcity/larp`](https://github.com/larpcity/larp) — core compatibility layer & upstream patches (GPL-3.0-or-later)
- [`RicerBoy/DropItLikeItsHot`](https://github.com/RicerBoy/DropItLikeItsHot) — readback seqlock, `LARP_SYNC_AFTER_GUARD`, `submitahead`, `entries.rs`, `interphigh` (GPL-3.0)
- [`MrEikka/jaxe`](https://git.gtahub.st/MrEikka/jaxe) — RET-B reticles, intra-queue barrier pruning, fast-paths
- [`skuza-oss/vodka`](https://github.com/skuza-oss/vodka) & [`PKMNPlatin/vodka-amd`](https://github.com/PKMNPlatin/vodka-amd) — `VSH5`, `CardConstPool`, `LARP_RDNA_FLOAT`, narrowed Enhanced Buffer Barriers
- [`iceboerg00/larp-amd`](https://github.com/iceboerg00/larp-amd) — AMD RDNA foundations, `HOLD_STUCK` watchdog, `keep_display_on`
- [`iamsandakelum/ravana`](https://git.gtahub.st/github/iamsandakelum--ravana), [`TrustNo1/Darner`](https://git.gtahub.st/TrustNo1/Darner), [`gimzzy/GimzzyLarp`](https://git.gtahub.st/gimzzy/GimzzyLarp), and [`VictoryX-dev/Revive`](https://github.com/VictoryX-dev/Revive) — shader, guard, and stability contributions
