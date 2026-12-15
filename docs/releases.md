# Releases — Which Build Should I Download?

Official releases are published on [GitHub (`r3vansith/LarperZ3n`)](https://github.com/r3vansith/LarperZ3n/releases) and mirrored on [`git.gtahub.st/r3vansith/LarperZ3n`](https://git.gtahub.st/r3vansith/LarperZ3n).

## Binaries in Each Release

LarperZ3n ships **source code and clean executables only** (GPL-3.0-or-later). No proprietary vendor DLLs (DLSS, FSR, XeSS, Streamline) or game assets are bundled.

| File | Target CPU | Recommended For |
| :--- | :--- | :--- |
| `larperzen-x86-64-v3.exe` | AVX2 / BMI2 (Intel Haswell+, AMD Zen+) | Universal Windows 11 build (default choice for most PCs). |
| `larperzen-znver3.exe` | Native AMD Zen 3 (`-C target-cpu=znver3`) | AMD Ryzen 5000+ CPUs (including Ryzen 5 5600). |
| `SHA256SUMS.txt` | — | Verifiable SHA-256 checksums for every release binary. |

> **Optional upscaler pairing:** Pair with [**PUNKSCALER**](https://github.com/r3vansith/punkscaler) (`winmm.dll`) as a decoupled external plugin for **OpenSR / FSR 4**, keeping `[Spoofing] Dxgi = false` in `OptiScaler.ini`.

## Updating Without Recompiling Shaders

Replace your existing `bin\larperzen.exe` (or `bin\larp.exe`) while keeping your `cache\`, `data\`, and `game-dir.txt` intact. Starting from an empty `cache\` forces a full shader recompile.

Native Windows pipeline blobs are stored per adapter and driver version (`cache\pipelines\blobs-windows-v1-<adapter>-<driver>-plain`), so GPU driver updates cleanly start a separate cache folder.

## Shader Cache (`VSH5`) Policy

Every release note states its shader cache impact:

| Label | Meaning |
| :--- | :--- |
| **0-rebuild (`NONE`)** | Drop-in binary update. Existing `VSH5` shader and pipeline caches are reused immediately. |
| **1 controlled rebuild (`VSH5`)** | `crates/larp-shader/` or `shaders/replace/` changed. First launch recompiles shaders once (~25 s on a 6-core Ryzen 5 5600); subsequent launches reuse the new cache. |

## Verifying a Download

Check the binary hash against `SHA256SUMS.txt` in PowerShell:

```powershell
Get-FileHash .\larperzen-x86-64-v3.exe -Algorithm SHA256
```
