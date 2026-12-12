# LarperZ3n

[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue.svg)](LICENSE)
[![CI](https://github.com/r3vansith/LarperZ3n/actions/workflows/ci.yml/badge.svg)](https://github.com/r3vansith/LarperZ3n/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/r3vansith/LarperZ3n)](https://github.com/r3vansith/LarperZ3n/releases/latest)

An AMD RDNA 4 & Zen 3-tuned fork of [`larpcity/larp`](https://github.com/larpcity/larp) focused on visual correctness, native Ray Reconstruction (`DLSS-D` / OpenRR) without DXGI vendor spoofing, GPU-aware frame pacing, and CPU/I/O efficiency on 6-core Ryzen systems.

> **License:** GPL-3.0 (see [`LICENSE`](LICENSE)).  
> **Redistribution policy:** This repository contains **source code only**. No proprietary vendor SDKs (DLSS, FSR, XeSS, Streamline) or game assets are bundled or redistributed here.  
> **Mirrors:** [GitHub (`r3vansith/LarperZ3n`)](https://github.com/r3vansith/LarperZ3n) · [git.gtahub.st (`r3vansith/LarperZ3n`)](https://git.gtahub.st/r3vansith/LarperZ3n)

---

## Quick Start (Recommended)

1. Download the latest release from [**Releases**](https://github.com/r3vansith/LarperZ3n/releases/latest) (`Setup-LarperZ3n` + `larperzen-x86-64-v3.exe` or `larperzen-znver3.exe` for Ryzen 5000+ + `SDL3.dll` + `SHA256SUMS.txt`).
2. Run **`Setup-LarperZ3n.cmd`** (`tools/setup-larperzen/`) to:
   - Auto-detect CPU target (`znver3` on Ryzen 5000+ / `x86-64-v3` universal AVX2/BMI2) and verify `SHA256SUMS.txt`.
   - Optionally install [**PUNKSCALER**](https://github.com/r3vansith/punkscaler) (`winmm.dll`) as a decoupled external plugin for OpenRR FP8 + FlipMeter DX12.
   - Run the local **BYO-DLL scanner** (locates vendor DLLs you already own in local Steam/Epic/Xbox installs without redistributing proprietary binaries).
   - Configure `settings.ini` / `OptiScaler.ini` and launch directly from the built-in Play bar.

See [**`docs/RDNA4-TUNING.md`**](docs/RDNA4-TUNING.md) for full RDNA 4 configuration details and [**`CHANGELOG.md`**](CHANGELOG.md) for release history.

---

## Verified Benchmarks (AMD RDNA 4 + Zen 3)

Tested on **AMD Radeon RX 9060 XT 16 GB (RDNA 4 / Navi 44)** + **AMD Ryzen 5 5600 (6c/12t Zen 3)** + **32 GB RAM** + **Windows 11 26H2** paired with PUNKSCALER (`winmm.dll`, `Dxgi = false`):

| Metric | Measured Result |
|---|---|
| Base -> 4x Frame Generation (FlipMeter DX12) | **29 -> 116 FPS** (`8.6 ms` flat pacing, `0.6-1.0 ms` median delta) |
| OpenRR FP8 stability (`v0.1.7` 83-min session) | **44,699 continuous frames** @ `6.46 ms` avg, `0` errors, `0` fallbacks |
| OpenRR FP8 stability (`v0.1.8` `#4764`+`#5930`) | **8,097+ continuous frames** @ `6.32-6.49 ms` avg, `0` errors/fallbacks |
| Interiors & planar mirrors | `0` `OpenRR <-> OpenSR` ping-pong loops or FG resets |

---

## Key Features & Differences vs. Upstream

### 1. AMD RDNA 4 Visual & Shader Fixes
- **Headlight / emissive retroreflection shimmer fix (`#3834`):** Disables `heap_first_lane` selectively for `PS_PBR_MATERIAL_EMISSIVE_RETROREFLECTION` (`0x68dea1664fd536f4`) via `Rules::no_heap_first_lane`, eliminating wave-wide descriptor corruption on headlight edges while keeping AMD `#151`/`#636` protection active everywhere else.
- **Signage & edge fixes (`interphigh`, `#2998`, `#2910`):**
  - `LARP_INTERP_HIGH_HALF=1` (on by default): fixes `v_interp_p2_f16` respecting `op_sel[3]`, `omod`, and `clamp`.
  - `LARP_FOG_TILE_BOUNDS=1` (on by default, `#2998`): prevents sky-colored fog tile rectangles over foreground geometry.
  - `LARP_ANISO_16=1` (opt-in, `#2910`): 16x anisotropic filtering override for sharper angled signage under upscalers.
- **Foliage & shadow stability:** Includes `#3535` (`LARP_KILLS_GO_ON` for AMD foliage quad-partner outlines), `#432` / `#2586` (32-lane tiled shadows), and `#3251` (rounded reciprocal SSR 4x4 fix).

### 2. Native NGX `DLSS-D` / OpenRR Integration (`Dxgi = false`)
- Full G-buffer guide capture & decode (`gbuffer.rs`, `rrdecode.rs`, `watermask.rs`, `rrspec.rs`, `rrhold.rs`, `rrfixes.rs`) with `dlss-rr` exposed in `F10` / `settings.ini` without requiring NVIDIA vendor spoofing.
- **Anti-ping-pong mirror/interior fix:** `gbuffer.rs` ignores smaller secondary planar reflection G-buffers while a fresh main G-buffer (<= 2 frames) is active, eliminating `OpenRR <-> OpenSR` fallback loops and FG resets in interiors.
- Designed to pair cleanly with [**PUNKSCALER**](https://github.com/r3vansith/punkscaler) as a strictly decoupled external plugin (`winmm.dll`) for OpenRR FP8 and FlipMeter DX12.

### 3. Native GPU-Aware Frame Pacer & Submit Pipeline
- **`pacer.rs` (`LARP_GPU_PACER`, on by default):** Waitable DXGI swapchain (`DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`, max latency 2) + hybrid high-resolution waitable timer (`CreateWaitableTimerExW`) + QPC spin-wait tail + automatic bypass when Frame Generation (`dlssfg`/`slfg`) is active.
- **`submitahead.rs` (`LARP_SUBMIT_AHEAD`):** Dedicated `larp-submit-ahead` thread to overlap command preparation and submission.

### 4. CPU, Memory & I/O Optimizations (Zen 3 / 6-Core Friendly)
- **AVX2/BMI2 BCPack & BC7 decoder (`#4764`) + dynamic descriptor wrap-around (`#5930`):** Fast-path SIMD texture decoding (`bcpack/avx2.rs`, `bc7_fast.rs`, 59/59 unit tests passing) and safer descriptor wrap-around for long sessions.
- **Paged descriptor table (`descriptor/entries.rs`, `LARP_VIEWS_TABLE_TRIM=1`):** 4096-entry paged table with bitset tracking to keep long-session memory flat.
- **Audio & barrier hot-paths:** `#2264` (AVX2+FMA partitioned DSP convolution), `#1485` (global barrier subsumption), `#3035` (once-per-frame mip trim fast-path), `#3372` (bounded release device wait).
- **Streaming & descriptor throughput:** `#3635` + `copy_block` (multi-threaded coalesced texture detiling across up to 4 threads), `#3859` (8-shard unlocked `heapfeed.rs`, `LARP_OPT_FEED_UNLOCKED`), `#4434` (single-compile shader queue), `#5145` (staging slot clear), `#4726` (immediate stale span release), `#5356` (DirectStorage 10 GiB free-space guard).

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

Run format/decoder unit tests:
```bat
cargo test -p larp-formats --lib --locked
```

---

## Recommended RDNA 4 Setup (with PUNKSCALER)

LarperZ3n works standalone with native FSR 4, or paired with [**PUNKSCALER**](https://github.com/r3vansith/punkscaler) (`winmm.dll`) for OpenRR FP8 + FlipMeter DX12:

- Keep **`[Spoofing] Dxgi = false`** in `OptiScaler.ini` so all AMD hardware workarounds inside LarperZ3n stay active.
- Recommended `OptiScaler.ini` baseline for RDNA 4:
  - `RrBackend = openrr`, `Fp8 = true`, `NrBackend = off`, `AmdGraphicsWait = 0`
  - `MochizukiRenoIntensity = auto`, `MochizukiRenoLocalTone = auto`
  - `[fakenvapi]` and `[DLSSG]` overrides set to `auto`
- Set `rt_local_shadows = low` in `settings.ini` to avoid upstream 16x16 RT local shadow blocks indoors.

---

## Known Upstream Issues
- **Body hair / backlit hair artifacts:** Pixelated/bright body hair and backlit hair halo/shadow issues are open upstream across both NVIDIA and AMD (`larpcity/larp` `#3850`, `#5822`, `#4938`, `#4930`).

---

## Credits & Upstream Projects
- [`larpcity/larp`](https://github.com/larpcity/larp) - core emulator & upstream patches (GPL-3.0)
- [`RicerBoy/DropItLikeItsHot`](https://github.com/RicerBoy/DropItLikeItsHot) - G-buffer/RR decode, `watermask`/`rrspec`/`rrhold`, `submitahead`, `entries.rs`, `interphigh` (GPL-3.0)
- `larp-amd` / `cnf-larp-amd` - AMD wave32/wave64 & RDNA foundation patches