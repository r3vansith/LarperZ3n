# LarperZ3n

[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue.svg)](LICENSE)
[![CI](https://github.com/r3vansith/LarperZ3n/actions/workflows/ci.yml/badge.svg)](https://github.com/r3vansith/LarperZ3n/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/r3vansith/LarperZ3n)](https://github.com/r3vansith/LarperZ3n/releases/latest)

An AMD RDNA 4 & Zen 3-tuned fork of [`larpcity/larp`](https://github.com/larpcity/larp) focused on visual correctness, native RDNA shader & barrier efficiency, ReBAR staging, and low-overhead CPU/I/O throughput on 6-core Ryzen systems â€” designed to pair cleanly with decoupled **OpenSR / FSR 4** via [**PUNKSCALER**](https://github.com/r3vansith/punkscaler) without DXGI vendor spoofing.

> **License:** GPL-3.0-or-later (see [`LICENSE`](LICENSE)).  
> **Redistribution policy:** This repository contains **source code only**. No proprietary vendor SDKs (DLSS, FSR, XeSS, Streamline) or game assets are bundled or redistributed here.  
> **Mirrors:** [GitHub (`r3vansith/LarperZ3n`)](https://github.com/r3vansith/LarperZ3n) Â· [git.gtahub.st (`r3vansith/LarperZ3n`)](https://git.gtahub.st/r3vansith/LarperZ3n)

---

## Quick Start (Recommended)

1. Download the latest release (**`v0.3.0`** / internal milestone `v0.12.0`) from [**Releases**](https://github.com/r3vansith/LarperZ3n/releases/latest):
   - **`larperzen-x86-64-v3.exe`** â€” Universal modern x86-64 build (AVX2 / BMI2 â€” Intel Haswell+ / AMD Zen+).
   - **`larperzen-znver3.exe`** â€” Native Zen 3 build (`-C target-cpu=znver3`, AMD Ryzen 5000+).
   - **`SHA256SUMS.txt`** â€” Verifiable checksums for all release binaries.
2. Pair optionally with [**PUNKSCALER**](https://github.com/r3vansith/punkscaler) (`winmm.dll`) as a strictly decoupled external plugin for **OpenSR / FSR 4**, keeping `[Spoofing] Dxgi = false` in `OptiScaler.ini`.
3. Run **Setup-LarperZ3n.cmd** (	ools/setup-larperzen/) for automated SHA-256 verification, CPU target detection, and local BYO-DLL scanning (see [CHANGELOG.md](CHANGELOG.md) and [docs/RDNA4-TUNING.md](docs/RDNA4-TUNING.md)).
4. **Shader Cache (VSH5):** Updating from `v0.2.0` (`v0.8.1-ola10c`) triggers **1 controlled shader cache rebuild** (`~25 s` for ~94.6k pipelines on 6C/12T).

---

## Verified Benchmarks (AMD RDNA 4 + Zen 3 â€” `v0.3.0` / `v0.12.0`)

Tested on **AMD Radeon RX 9060 XT 16 GB (RDNA 4 / `gfx1200`)** + **AMD Ryzen 5 5600 (6C/12T Zen 3)** + **32 GB DDR4** + **Windows 11** paired with PUNKSCALER (`winmm.dll`, `Dxgi = false`, OpenSR / FSR 4, **`Normal`** CPU priority, `0` errors, `0` TDRs):

| Scene / Metric | Measured Result |
|---|---|
| Dense city floor (`9.7kâ€“11.7k draws/frame`) | **`24.7â€“29.1 FPS`** (`28.0 FPS` @ `10,868 draws`, `29.1 FPS` @ `9,731 draws`, GPU `82â€“96% busy`) |
| Mid-density scenes (`5.6kâ€“7.9k draws/frame`) | **`30.4â€“33.1 FPS`** (`0` crashes, `0` dropped pipelines) |
| CPU `preparing` (`7.5kâ€“8.9k draws/frame`) | **`6.4â€“7.7 ms`** (`8.1 ms` at `11,204 draws/frame` peak) |
| ReBAR `GPU_UPLOAD` staging (`#6738`) | **`182 MB`** card-mapped VRAM, copies **`0.0â€“0.1 ms`** (`0.2â€“0.3 MB/frame`) |

---

## Key Features & Differences vs. Upstream

### 1. AMD RDNA 4 Shaders, Reticles & Visual Fixes
- **Native RDNA float instructions (`LARP_RDNA_FLOAT=0xf`):** Native `v_fract_f32`, `v_mul_legacy_f32`, `max_min`, and `med3`, lifting the dense-city floor from `21.7â€“23.7` to **`24.7â€“29.1 FPS`**.
- **Expanded cone-gating & SCC precision:** `opt/guarded.rs` coverage for `dx.op.sampleGrad` and `Int(_)`/`Half`/`Float`/`Double` selects, plus `#1837` signed scalar overflow SCC fixes (`s_add_i32`, `s_addk_i32`, `s_sub_i32`).
- **RDNA 4 weapon reticles (`RET-B`):** `emit/relay.rs`, `pipeline/host/ret_b.rs`, and `draw/ret_b.rs` with Wave64 support on Wave32-capped hosts and `bundle_run` recycling.
- **Shadow, hair & window fixes:**
  - Night skyscraper window flicker fix (`#5243` / `#3622`, `CS_DistanceWindowEmissivesCulling` Enhanced Barrier).
  - Reverted `#518` auto-TAA override (eliminates grainy facade/palm shadows under FSR/OpenSR/DLSS/XeSS).
  - All 4 `CS_ShadowRenderTiledMiscHair*` shaders added to AMD `LARP_NATIVE_WAVE64` (eliminates blocky hair/fur shadows).
  - Headlight/emissive shimmer fix (`#3834`), `LARP_INTERP_HIGH_HALF=1`, `LARP_FOG_TILE_BOUNDS=1`, `LARP_ANISO_16=1`, `LARP_AMD_GLASS_PREPASS=1`, and `LARP_KILLS_GO_ON=all`.
- **`VSH5` cache & `CardConstPool`:** Preserved sidecars, narrowed Enhanced Buffer Barriers, and `SYNC_CLEAR_UAV = 0x8000` fix (`LARP_PROMOTE_BINDINGS=0` by default on RDNA 4).

### 2. CPU Hot-Path, Intra-Queue Barriers & ReBAR
- **32 MiB ReBAR `GPU_UPLOAD` arenas (`#6738`):** Card-mapped staging on native Windows (capped at 80% VRAM).
- **Intra-queue barrier pruning:** `BARRIER_DEDUP`, `TEX_DEDUP`, `CROSS_DEDUP`, `RANGE_DEDUP`, `NARROW_SYNC`, `CHAIN_COLLAPSE`, `Readâ†’Read` drop, per-buffer RT `PostCopyBarriers` (`#6757`), and `LARP_SYNC_AFTER_GUARD`.
- **6-core Zen 3 hot-path cuts:** Lock-free `titleviews.rs` seqlock (`#1260`/`#1926`), `SingleSlots` 64, `#[repr(C)] TablePlan` in CL0, flat `SHAPE_PAGES` + 512 64 B `Stripe`s, `Pending::fast_ready`, SSE2 `safecopy` (`<= 1 KiB`), `mimalloc` v3, `LARP_UPLOAD_POOL`, LPT subrender scheduling, and `Normal` default process priority.

### 3. Stability & Code Hygiene
- **Race-free readbacks (`dlih 1.4.2`):** `upload_snapshot` seqlock with `Acquire`/`Release` ordering and `resend` flag in `copyback/readbacks.rs` and `shadow.rs`.
- **Pipeline compile watchdog (`iceboerg 4.7.3`):** `HOLD_STUCK = 180s` guard in `pipeline/make.rs` plus `keep_display_on` during controller play.
- **Verified build health:** `358/358` `larp-gpu` unit tests passing and **0 compiler warnings** in `larp-gpu` and `apps/larp`.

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
  - `NrBackend = off`, `AmdGraphicsWait = 0`
  - `MochizukiRenoIntensity = auto`, `MochizukiRenoLocalTone = auto`
  - `[fakenvapi]` and `[DLSSG]` overrides set to `auto`
- Keep process priority at **`Normal`** (`LARP_OPT_RECORD_PRIORITY=1`, `LARP_STORAGE_PRIORITY=below_normal`).

---

## Credits & Upstream Projects
- [`larpcity/larp`](https://github.com/larpcity/larp) â€” core compatibility layer & upstream patches (GPL-3.0-or-later)
- [`RicerBoy/DropItLikeItsHot`](https://github.com/RicerBoy/DropItLikeItsHot) â€” readback seqlock, `LARP_SYNC_AFTER_GUARD`, `submitahead`, `entries.rs`, `interphigh` (GPL-3.0)
- [`MrEikka/jaxe`](https://git.gtahub.st/MrEikka/jaxe) â€” RET-B reticles, intra-queue barrier pruning, fast-paths
- [`skuza-oss/vodka`](https://github.com/skuza-oss/vodka) & [`PKMNPlatin/vodka-amd`](https://github.com/PKMNPlatin/vodka-amd) â€” `VSH5`, `CardConstPool`, `LARP_RDNA_FLOAT`, narrowed Enhanced Buffer Barriers
- [`iceboerg00/larp-amd`](https://github.com/iceboerg00/larp-amd) â€” AMD RDNA foundations, `HOLD_STUCK` watchdog, `keep_display_on`
- [`iamsandakelum/ravana`](https://git.gtahub.st/github/iamsandakelum--ravana), [`TrustNo1/Darner`](https://git.gtahub.st/TrustNo1/Darner), [`gimzzy/GimzzyLarp`](https://git.gtahub.st/gimzzy/GimzzyLarp), and [`VictoryX-dev/Revive`](https://github.com/VictoryX-dev/Revive) â€” shader, guard, and stability contributions
