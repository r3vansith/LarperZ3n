# Changelog

All notable changes to **LarperZ3n** (AMD RDNA 4 & Zen 3–tuned fork of [`larpcity/larp`](https://github.com/larpcity/larp)) are documented in this file.

## [v0.1.8] — 2026-12-11
### Added & Improved
- **AVX2/BMI2 BCPack texture decoder (`#4764`):** Fast-path AVX2/BMI2 BC7 and BCPack decoding (`crates/larp-formats/src/bcpack/avx2.rs`, `bc7_fast.rs`, 59/59 unit tests passing) to accelerate texture streaming on modern x86-64 CPUs.
- **Dynamic descriptor wrap-around (`#5930`):** Safer descriptor allocation wrap-around in `crates/larp-gpu/src/descriptor/host.rs` for long gameplay sessions and rapid scene transitions.
- **Modular `Setup-LarperZ3n` launcher & BYO-DLL scanner (`tools/setup-larperzen/`):** Resizable tonal-graphite UI with built-in **Play** bar, `F10 / settings.ini` and `PUNKSCALER / OptiScaler.ini` editors, GitHub Releases API updater with SHA-256 verification, and local Bring-Your-Own-DLL scanner (zero proprietary DLL redistribution).
- **Validation:** Verified in-game with 0 errors/warnings and OpenRR FP8 `8,097+` continuous frames @ `6.32–6.49 ms` avg, 0 fallbacks.

## [v0.1.7-fase2] — 2026-12-11
### Added & Improved
- **Multi-threaded coalesced texture detiling (`#3635` + `copy_block`):** Splits large texture detile workloads across up to 4 worker threads to reduce streaming frame-time spikes on 6-core CPUs.
- **8-shard unlocked descriptor heap feeder (`#3859`, `LARP_OPT_FEED_UNLOCKED`):** Replaces the global descriptor feed lock with 8 lock-free shards to lower CPU contention during dense draw-call bursts.
- **Staging & I/O stability batch (Fase 2A):**
  - `#5145`: Staging slot clear hygiene.
  - `#4726`: Immediate stale span release.
  - `#5356`: DirectStorage 10 GiB free-space guard.
  - `#4434`: Single-compile shader queue deduplication.
- **Validation:** Verified in an 83-minute continuous gameplay session (0 errors/stalls, OpenRR FP8 `44,699` frames @ `6.46 ms` avg, 0 fallbacks).

## [v0.1.6-fase4-4] — 2026-12-11
### Added
- **Native GPU-aware frame pacer (`pacer.rs`, `LARP_GPU_PACER=1` by default):**
  - Waitable DXGI swapchain (`DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`, max latency 2).
  - Hybrid high-resolution waitable timer (`CreateWaitableTimerExW`) + QPC spin-wait tail.
  - Automatic bypass whenever Frame Generation (`dlssfg` / `slfg`) is active so external FG pacers (such as FlipMeter DX12) are never double-paced.

## [v0.1.5-fase4-3] — 2026-12-11
### Improved
- **Paged descriptor table (`descriptor/entries.rs`, `LARP_VIEWS_TABLE_TRIM=1`):** 4096-entry paged table with bitset tracking to keep long-session memory usage flat.
- **CPU & GPU hot-path optimizations:**
  - `#2264`: AVX2 + FMA partitioned DSP audio convolution.
  - `#1485`: Global barrier subsumption.
  - `#3035`: Once-per-frame mip-trim fast path.
  - `#3372`: Bounded release device wait.

## [v0.1.4-fase4-2] — 2026-12-11
### Fixed & Improved
- **Signage & visual correctness batch:**
  - `LARP_INTERP_HIGH_HALF=1` (default on): fixes `v_interp_p2_f16` handling of `op_sel[3]`, `omod`, and `clamp`.
  - `LARP_FOG_TILE_BOUNDS=1` (default on, `#2998`): prevents sky-colored fog tile rectangles over foreground geometry.
  - `LARP_ANISO_16=1` (opt-in, `#2910`): 16x anisotropic filtering override for sharper angled signage under upscalers.

## [v0.1.3-plan-a] — 2026-12-11
### Added
- **Dedicated submit-prep thread (`submitahead.rs`, `LARP_SUBMIT_AHEAD`):** Overlaps command list preparation and queue submission to smooth out CPU-bound bursts.

## [v0.1.2-openrr] — 2026-12-11
### Added & Fixed
- **Native NGX `DLSS-D` / OpenRR integration (`Dxgi = false`):** Full G-buffer guide capture and decode (`gbuffer.rs`, `rrdecode.rs`, `watermask.rs`, `rrspec.rs`, `rrhold.rs`, `rrfixes.rs`) with `dlss-rr` exposed in `F10` / `settings.ini` without NVIDIA DXGI vendor spoofing.
- **Anti-ping-pong mirror/interior fix:** `gbuffer.rs` ignores smaller secondary planar reflection G-buffers while a fresh main G-buffer (≤2 frames) is active, stopping `OpenRR ↔ OpenSR` fallback loops and FG resets in interiors.

## [v0.1.1-fix3834] — 2026-12-11
### Fixed
- **Headlight / emissive retroreflection shimmer fix (`#3834`):** Selectively disables AMD `heap_first_lane` for `PS_PBR_MATERIAL_EMISSIVE_RETROREFLECTION` (`0x68dea1664fd536f4`) via `Rules::no_heap_first_lane`, fixing wave-wide descriptor corruption on night headlights while keeping `#151`/`#636` protection active everywhere else.
- **Baseline AMD stability ports:** `#3535` (`LARP_KILLS_GO_ON` foliage quad-partner outlines), `#3986` (incremental descriptor stage sweep outside submit lock), `#3251` (rounded reciprocal SSR 4x4 fix), `#4477` (`WaitOnAddress` fence), `#4178` (`heap_buffers` cache), `#3746` (pager backoff), and `#4014` (DirectStorage realtime priority).
