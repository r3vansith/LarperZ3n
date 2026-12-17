//! Zen 3 / 3D V-Cache tuned AVX2 `memcpy`, `memmove`, and `memset` overrides
//! for `VCRUNTIME140.dll`.
//!
//! Profiling `game_scarlett_master.exe` under Proton on AMD Zen 3 (5800X3D)
//! showed `vcruntime140.dll` taking ~2.8% of total process CPU because:
//! 1. Copies in `8 KiB .. 1.5 MiB` take the ERMS `rep movsb` path (~0.61% CPU
//!    at that single instruction), which underperforms unrolled AVX2 on Zen 3.
//! 2. Copies `> 1.5 MiB` switch to `vmovntdq` non-temporal stores, bypassing
//!    the 96 MiB L3 cache and running 2.5-3.0x slower than temporal AVX2 up to
//!    4 MiB.
//! 3. `memset` (~0.79% CPU) checks four CPU/threshold globals on every >32 B
//!    call, aligns to 32 B instead of 64 B, and routes medium clears through
//!    ERMS `rep stosb`.
//!
//! Both `memcpy` and `memmove` route to the same overlap-safe AVX2 routine
//! (matching MSVC `vcruntime140`'s guarantee that `memcpy` tolerates overlap),
//! keeping temporal 64-byte-aligned `vmovdqa` + `prefetcht0` stores up to
//! 4 MiB and switching to `vmovntdq` + `prefetchnta` + `sfence` at >= 4 MiB.
//! `memset` uses branch-minimal AVX2 stores (128 B loop <= 4 KiB, 64B-aligned
//! 256 B `vmovdqa` loop up to 8 MiB, `vmovntdq` + `sfence` at >= 8 MiB).
//! Other `VCRUNTIME140.dll` exports (`memcmp`, `strchr`, etc.) are left
//! unexported here so `HleResolver` passes them straight to the host DLL.
//!
//! Set `LARP_FAST_MEMCPY=0` (or `off`) to fall back to host `VCRUNTIME140.dll`.
//!
//! When enabled, we also patch `vodka.exe`'s own PE Import Address Table for
//! `VCRUNTIME140.dll` (`memcpy`, `memmove`, `memset`) once at startup so
//! `dstorage`, `larp-list`, `larp-land`, `larp-apu`, and `larp-gpu` also stop
//! falling through to Microsoft's ERMS `rep movsb`/`rep stosb` and 1.5 MiB NT
//! paths (~1.4% total CPU in a 5-minute Vice City drive).

use crate::HleModule;

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".section .text,\"xr\"",
    ".p2align 4",
    ".globl larp_vcruntime_memmove_avx2",
    ".def larp_vcruntime_memmove_avx2; .scl 2; .type 32; .endef",
    ".seh_proc larp_vcruntime_memmove_avx2",
    "larp_vcruntime_memmove_avx2:",
    ".seh_endprologue",
    // Windows x64 ABI: rcx = dst, rdx = src, r8 = len, returns rax = original dst.
    // Uses only volatile registers (rax, rcx, rdx, r8..r11, xmm0..xmm3 / ymm0..ymm3).
    "mov rax, rcx",
    "cmp r8, 32",
    "ja 20f",

    // --- 0..=32 bytes (no YMM dirtied, no vzeroupper needed) ---
    "cmp r8, 16",
    "jb 10f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmm1, xmmword ptr [rdx + r8 - 16]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "vmovdqu xmmword ptr [rcx + r8 - 16], xmm1",
    "ret",

    "10:",
    "cmp r8, 8",
    "jb 11f",
    "mov r9, qword ptr [rdx]",
    "mov r10, qword ptr [rdx + r8 - 8]",
    "mov qword ptr [rcx], r9",
    "mov qword ptr [rcx + r8 - 8], r10",
    "ret",

    "11:",
    "cmp r8, 4",
    "jb 12f",
    "mov r9d, dword ptr [rdx]",
    "mov r10d, dword ptr [rdx + r8 - 4]",
    "mov dword ptr [rcx], r9d",
    "mov dword ptr [rcx + r8 - 4], r10d",
    "ret",

    "12:",
    "test r8, r8",
    "jz 19f",
    "movzx r9d, byte ptr [rdx]",
    "mov r11, r8",
    "shr r11, 1",
    "movzx r10d, byte ptr [rdx + r11]",
    "movzx edx, byte ptr [rdx + r8 - 1]",
    "mov byte ptr [rcx], r9b",
    "mov byte ptr [rcx + r11], r10b",
    "mov byte ptr [rcx + r8 - 1], dl",
    "19:",
    "ret",

    // --- > 32 bytes ---
    "20:",
    "cmp r8, 128",
    "ja 30f",

    // --- 33..=128 bytes (overlap-safe: load all before storing any) ---
    "21:",
    "cmp r8, 64",
    "ja 22f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + r8 - 32]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + r8 - 32], ymm1",
    "vzeroupper",
    "ret",

    "22:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + r8 - 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + r8 - 32]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "vmovdqu ymmword ptr [rcx + r8 - 64], ymm2",
    "vmovdqu ymmword ptr [rcx + r8 - 32], ymm3",
    "vzeroupper",
    "ret",

    // --- > 128 bytes: check identity & overlap direction ---
    "30:",
    "cmp rcx, rdx",
    "je 19b",
    "mov r9, rcx",
    "sub r9, rdx",
    "cmp r9, r8",
    "jb 60f", // dst > src && dst < src + len -> backward copy

    // Forward copy: for <= 4 KiB (L1D-resident) skip alignment/prefetch setup
    // and run the tight unaligned 128 B AVX2 loop directly; also use it when
    // forward overlap gap 0 < (src - dst) < 64 so 64 B head alignment never
    // touches unread source bytes.
    "cmp r8, 4096",
    "jbe 55f",
    "mov r9, rdx",
    "sub r9, rcx",
    "cmp r9, 64",
    "jb 55f",

    // Align dst (rcx) to 64 bytes so every 128 B loop iteration writes two full
    // 64 B cache lines cleanly with aligned `vmovdqa`/`vmovntdq`.
    "test rcx, 63",
    "jz 35f",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "mov r9, rcx",
    "and r9, 63",
    "mov r10, 64",
    "sub r10, r9",
    "add rcx, r10",
    "add rdx, r10",
    "sub r8, r10",

    "35:",
    "mov r9, r8",
    "shr r9, 7",
    "jz 50f",
    // Keep temporal stores up to 4 MiB so medium/large copies stay hot in the
    // 5800X3D's 96 MiB L3 cache; switch to non-temporal streaming at >= 4 MiB.
    "cmp r8, 4194304",
    "jae 45f",

    ".p2align 4",
    "40:",
    "prefetcht0 [rdx + 512]",
    "prefetcht0 [rdx + 576]",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "dec r9",
    "jnz 40b",
    "and r8, 127",
    "jmp 50f",

    ".p2align 4",
    "45:",
    "prefetchnta [rdx + 512]",
    "prefetchnta [rdx + 576]",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "dec r9",
    "jnz 45b",
    "sfence",
    "and r8, 127",

    // --- Post-YMM-loop overlap-safe tail (0..=128 bytes), always finishes with vzeroupper ---
    "50:",
    "cmp r8, 32",
    "ja 21b",
    "cmp r8, 16",
    "jb 51f",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmm1, xmmword ptr [rdx + r8 - 16]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "vmovdqu xmmword ptr [rcx + r8 - 16], xmm1",
    "vzeroupper",
    "ret",

    "51:",
    "cmp r8, 8",
    "jb 52f",
    "mov r9, qword ptr [rdx]",
    "mov r10, qword ptr [rdx + r8 - 8]",
    "mov qword ptr [rcx], r9",
    "mov qword ptr [rcx + r8 - 8], r10",
    "vzeroupper",
    "ret",

    "52:",
    "cmp r8, 4",
    "jb 53f",
    "mov r9d, dword ptr [rdx]",
    "mov r10d, dword ptr [rdx + r8 - 4]",
    "mov dword ptr [rcx], r9d",
    "mov dword ptr [rcx + r8 - 4], r10d",
    "vzeroupper",
    "ret",

    "53:",
    "test r8, r8",
    "jz 54f",
    "movzx r9d, byte ptr [rdx]",
    "mov r11, r8",
    "shr r11, 1",
    "movzx r10d, byte ptr [rdx + r11]",
    "movzx edx, byte ptr [rdx + r8 - 1]",
    "mov byte ptr [rcx], r9b",
    "mov byte ptr [rcx + r11], r10b",
    "mov byte ptr [rcx + r8 - 1], dl",
    "54:",
    "vzeroupper",
    "ret",

    // --- Forward overlapping copy with 0 < (src - dst) < 64 ---
    // Each 128 B iteration loads all 128 B before storing at rcx < rdx, so
    // rcx + 128 < rdx + 128 never clobbers unread source bytes.
    ".p2align 4",
    "55:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "vmovdqu ymmword ptr [rcx + 64], ymm2",
    "vmovdqu ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "cmp r8, 128",
    "jae 55b",
    "test r8, r8",
    "jz 54b",
    "jmp 50b",

    // --- Backward overlapping copy (dst > src && dst < src + len) ---
    "60:",
    "lea r10, [rcx + r8]",
    "lea r11, [rdx + r8]",
    ".p2align 4",
    "61:",
    "sub r10, 128",
    "sub r11, 128",
    "vmovdqu ymm0, ymmword ptr [r11 + 96]",
    "vmovdqu ymm1, ymmword ptr [r11 + 64]",
    "vmovdqu ymm2, ymmword ptr [r11 + 32]",
    "vmovdqu ymm3, ymmword ptr [r11]",
    "vmovdqu ymmword ptr [r10 + 96], ymm0",
    "vmovdqu ymmword ptr [r10 + 64], ymm1",
    "vmovdqu ymmword ptr [r10 + 32], ymm2",
    "vmovdqu ymmword ptr [r10], ymm3",
    "sub r8, 128",
    "cmp r8, 128",
    "ja 61b",
    "jmp 50b",
    ".seh_endproc",

    ".p2align 4",
    ".globl larp_vcruntime_memset_avx2",
    ".def larp_vcruntime_memset_avx2; .scl 2; .type 32; .endef",
    ".seh_proc larp_vcruntime_memset_avx2",
    "larp_vcruntime_memset_avx2:",
    ".seh_endprologue",
    // Windows x64 ABI: rcx = dst, edx = val (byte dl), r8 = len, returns rax = original dst.
    // Uses only volatile registers (rax, rcx, rdx, r8..r11, xmm0 / ymm0).
    "mov rax, rcx",
    "cmp r8, 32",
    "ja 20f",

    // --- 0..=32 bytes (no YMM dirtied, no vzeroupper needed) ---
    "movzx edx, dl",
    "mov r9, 0x0101010101010101",
    "imul rdx, r9",
    "cmp r8, 16",
    "jb 10f",
    "vmovq xmm0, rdx",
    "vpunpcklqdq xmm0, xmm0, xmm0",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "vmovdqu xmmword ptr [rcx + r8 - 16], xmm0",
    "ret",

    "10:",
    "cmp r8, 8",
    "jb 11f",
    "mov qword ptr [rcx], rdx",
    "mov qword ptr [rcx + r8 - 8], rdx",
    "ret",

    "11:",
    "cmp r8, 4",
    "jb 12f",
    "mov dword ptr [rcx], edx",
    "mov dword ptr [rcx + r8 - 4], edx",
    "ret",

    "12:",
    "test r8, r8",
    "jz 19f",
    "mov r10, r8",
    "shr r10, 1",
    "mov byte ptr [rcx], dl",
    "mov byte ptr [rcx + r10], dl",
    "mov byte ptr [rcx + r8 - 1], dl",
    "19:",
    "ret",

    // --- > 32 bytes: broadcast low byte into ymm0 ---
    "20:",
    "vmovd xmm0, edx",
    "vpbroadcastb ymm0, xmm0",
    "cmp r8, 128",
    "ja 30f",

    // --- 33..=128 bytes ---
    "cmp r8, 64",
    "ja 22f",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + r8 - 32], ymm0",
    "vzeroupper",
    "ret",

    "22:",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm0",
    "vmovdqu ymmword ptr [rcx + r8 - 64], ymm0",
    "vmovdqu ymmword ptr [rcx + r8 - 32], ymm0",
    "vzeroupper",
    "ret",

    // --- > 128 bytes ---
    "30:",
    "lea r9, [rcx + r8 - 128]",
    "cmp r8, 4096",
    "ja 40f",

    // --- 129..=4096 bytes (L1D-resident): tight 128 B loop + idempotent tail ---
    ".p2align 4",
    "35:",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm0",
    "vmovdqu ymmword ptr [rcx + 64], ymm0",
    "vmovdqu ymmword ptr [rcx + 96], ymm0",
    "add rcx, 128",
    "cmp rcx, r9",
    "jb 35b",

    "38:",
    "vmovdqu ymmword ptr [r9], ymm0",
    "vmovdqu ymmword ptr [r9 + 32], ymm0",
    "vmovdqu ymmword ptr [r9 + 64], ymm0",
    "vmovdqu ymmword ptr [r9 + 96], ymm0",
    "vzeroupper",
    "ret",

    // --- > 4096 bytes: align dst to 64 B, then 256 B aligned loop ---
    "40:",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm0",
    "and rcx, -64",
    "add rcx, 64",
    "lea r10, [rax + r8]",        // r10 = end
    "mov r11, r10",
    "sub r11, rcx",               // r11 = remaining bytes after 64 B alignment
    "shr r11, 8",                 // r11 = number of 256 B chunks
    "jz 50f",
    // Keep temporal stores up to 8 MiB (write-only footprint stays inside 96 MiB L3).
    "cmp r8, 8388608",
    "jae 45f",

    ".p2align 4",
    "42:",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm0",
    "vmovdqa ymmword ptr [rcx + 64], ymm0",
    "vmovdqa ymmword ptr [rcx + 96], ymm0",
    "vmovdqa ymmword ptr [rcx + 128], ymm0",
    "vmovdqa ymmword ptr [rcx + 160], ymm0",
    "vmovdqa ymmword ptr [rcx + 192], ymm0",
    "vmovdqa ymmword ptr [rcx + 224], ymm0",
    "add rcx, 256",
    "dec r11",
    "jnz 42b",
    "jmp 50f",

    ".p2align 4",
    "45:",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm0",
    "vmovntdq ymmword ptr [rcx + 64], ymm0",
    "vmovntdq ymmword ptr [rcx + 96], ymm0",
    "vmovntdq ymmword ptr [rcx + 128], ymm0",
    "vmovntdq ymmword ptr [rcx + 160], ymm0",
    "vmovntdq ymmword ptr [rcx + 192], ymm0",
    "vmovntdq ymmword ptr [rcx + 224], ymm0",
    "add rcx, 256",
    "dec r11",
    "jnz 45b",
    "sfence",

    // Tail after 256 B loop: 0..=255 bytes remaining between rcx and r10 (= r9 + 128).
    "50:",
    "cmp rcx, r9",
    "jae 38b",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm0",
    "vmovdqu ymmword ptr [rcx + 64], ymm0",
    "vmovdqu ymmword ptr [rcx + 96], ymm0",
    "jmp 38b",
    ".seh_endproc",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "win64" {
    fn larp_vcruntime_memmove_avx2(dst: *mut u8, src: *const u8, len: usize) -> *mut u8;
    fn larp_vcruntime_memset_avx2(dst: *mut u8, val: i32, len: usize) -> *mut u8;
}

fn enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return false;
        }
        !std::env::var("LARP_FAST_MEMCPY")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn patch_self_iat(memmove_addr: usize, memset_addr: usize) {
    use std::sync::Once;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

    static PATCHED: Once = Once::new();
    PATCHED.call_once(|| unsafe {
        let base = GetModuleHandleW(std::ptr::null()) as usize;
        if base == 0 {
            return;
        }
        // Validate MZ / PE64 headers.
        if (base as *const u16).read_unaligned() != 0x5a4d {
            return;
        }
        let e_lfanew = ((base + 0x3c) as *const u32).read_unaligned() as usize;
        let nt = base + e_lfanew;
        if (nt as *const u32).read_unaligned() != 0x0000_4550 {
            return;
        }
        // PE32+ OptionalHeader starts at nt + 0x18; Magic == 0x20b.
        if ((nt + 0x18) as *const u16).read_unaligned() != 0x020b {
            return;
        }
        // DataDirectory[1] (IMAGE_DIRECTORY_ENTRY_IMPORT) is at nt + 0x18 + 0x70 + 8 = nt + 0x90.
        let import_rva = ((nt + 0x90) as *const u32).read_unaligned() as usize;
        let import_size = ((nt + 0x94) as *const u32).read_unaligned() as usize;
        if import_rva == 0 || import_size < 20 {
            return;
        }

        let mut patched = 0usize;
        let mut desc = base + import_rva;
        let desc_end = desc + import_size;
        while desc + 20 <= desc_end {
            let orig_first_thunk = (desc as *const u32).read_unaligned() as usize;
            let name_rva = ((desc + 12) as *const u32).read_unaligned() as usize;
            let first_thunk = ((desc + 16) as *const u32).read_unaligned() as usize;
            if orig_first_thunk == 0 && name_rva == 0 && first_thunk == 0 {
                break;
            }
            desc += 20;
            if name_rva == 0 || first_thunk == 0 {
                continue;
            }
            let dll_cstr = std::ffi::CStr::from_ptr((base + name_rva) as *const std::ffi::c_char);
            let Ok(dll_name) = dll_cstr.to_str() else {
                continue;
            };
            if !dll_name.eq_ignore_ascii_case("vcruntime140.dll") {
                continue;
            }
            let mut int_ptr = (base + if orig_first_thunk != 0 { orig_first_thunk } else { first_thunk }) as *const u64;
            let mut iat_ptr = (base + first_thunk) as *mut usize;
            loop {
                let thunk = int_ptr.read_unaligned();
                if thunk == 0 {
                    break;
                }
                // Named import (high bit 63 clear).
                if (thunk & (1u64 << 63)) == 0 {
                    let hint_name = (base + (thunk as usize) + 2) as *const std::ffi::c_char;
                    if let Ok(sym) = std::ffi::CStr::from_ptr(hint_name).to_str() {
                        let target = match sym {
                            "memcpy" | "memmove" => Some(memmove_addr),
                            "memset" => Some(memset_addr),
                            _ => None,
                        };
                        if let Some(replacement) = target {
                            let mut old = 0u32;
                            if VirtualProtect(
                                iat_ptr.cast(),
                                std::mem::size_of::<usize>(),
                                PAGE_READWRITE,
                                &mut old,
                            ) != 0
                            {
                                (*(iat_ptr as *const AtomicUsize))
                                    .store(replacement, Ordering::Release);
                                let mut ignored = 0u32;
                                VirtualProtect(
                                    iat_ptr.cast(),
                                    std::mem::size_of::<usize>(),
                                    old,
                                    &mut ignored,
                                );
                                patched += 1;
                            }
                        }
                    }
                }
                int_ptr = int_ptr.add(1);
                iat_ptr = iat_ptr.add(1);
            }
        }
        if patched > 0 {
            tracing::info!(
                patched,
                "vcruntime: patched host larperzen.exe VCRUNTIME140.dll IAT (memcpy/memmove/memset)"
            );
        }
    });
}

pub fn module() -> HleModule {
    #[cfg(target_arch = "x86_64")]
    let exports = if enabled() {
        let memmove_addr = larp_vcruntime_memmove_avx2 as *const () as usize;
        let memset_addr = larp_vcruntime_memset_avx2 as *const () as usize;
        #[cfg(windows)]
        patch_self_iat(memmove_addr, memset_addr);
        vec![
            crate::HleExport { name: "memcpy", address: memmove_addr },
            crate::HleExport { name: "memmove", address: memmove_addr },
            crate::HleExport { name: "memset", address: memset_addr },
        ]
    } else {
        Vec::new()
    };
    #[cfg(not(target_arch = "x86_64"))]
    let exports = Vec::new();
    HleModule {
        name: "vcruntime",
        dlls: &["vcruntime140.dll", "vcruntime140_1.dll"],
        exports,
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn pattern(i: usize) -> u8 {
        ((i.wrapping_mul(131) ^ (i >> 3) ^ 0x5a) & 0xff) as u8
    }

    #[test]
    fn non_overlapping_all_sizes_and_alignments() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let sizes = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 95, 96, 127,
            128, 129, 191, 192, 255, 256, 257, 511, 512, 1023, 1024, 4096, 8192, 16385, 65537,
        ];
        let mut src = vec![0u8; 70000];
        let mut dst = vec![0u8; 70000];
        for (i, b) in src.iter_mut().enumerate() {
            *b = pattern(i);
        }
        for &len in &sizes {
            for &s_off in &[0usize, 1, 7, 15, 31, 33, 63] {
                for &d_off in &[0usize, 1, 7, 16, 31, 32, 63] {
                    dst.fill(0xee);
                    let ret = unsafe {
                        larp_vcruntime_memmove_avx2(
                            dst.as_mut_ptr().add(d_off),
                            src.as_ptr().add(s_off),
                            len,
                        )
                    };
                    assert_eq!(ret, unsafe { dst.as_mut_ptr().add(d_off) });
                    assert_eq!(&dst[d_off..d_off + len], &src[s_off..s_off + len], "len={len} s={s_off} d={d_off}");
                    if d_off > 0 {
                        assert_eq!(dst[d_off - 1], 0xee, "underwrite len={len} d={d_off}");
                    }
                    assert_eq!(dst[d_off + len], 0xee, "overwrite len={len} d={d_off}");
                }
            }
        }
    }

    #[test]
    fn overlapping_forward_backward_and_identity() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let sizes = [0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 513, 4097];
        let shifts = [0isize, 1, -1, 3, -3, 15, -15, 31, -31, 63, -63, 64, -64, 127, -127, 128, -128, 257, -257];
        let base_off = 512usize;
        let mut buf = vec![0u8; 6000];
        let mut ref_buf = vec![0u8; 6000];
        for &len in &sizes {
            for &shift in &shifts {
                for (i, b) in buf.iter_mut().enumerate() {
                    *b = pattern(i);
                }
                ref_buf.copy_from_slice(&buf);
                let src_off = base_off;
                let dst_off = (base_off as isize + shift) as usize;
                ref_buf.copy_within(src_off..src_off + len, dst_off);
                let ret = unsafe {
                    larp_vcruntime_memmove_avx2(
                        buf.as_mut_ptr().add(dst_off),
                        buf.as_ptr().add(src_off),
                        len,
                    )
                };
                assert_eq!(ret, unsafe { buf.as_mut_ptr().add(dst_off) });
                assert_eq!(buf, ref_buf, "overlap len={len} shift={shift}");
            }
        }
    }

    #[test]
    fn large_nt_threshold_copy() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let len = 4 * 1024 * 1024 + 137;
        let mut src = vec![0u8; len + 64];
        let mut dst = vec![0xaa_u8; len + 64];
        for (i, b) in src.iter_mut().enumerate() {
            *b = pattern(i);
        }
        let ret = unsafe {
            larp_vcruntime_memmove_avx2(dst.as_mut_ptr().add(13), src.as_ptr().add(7), len)
        };
        assert_eq!(ret, unsafe { dst.as_mut_ptr().add(13) });
        assert_eq!(&dst[13..13 + len], &src[7..7 + len]);
        assert_eq!(dst[12], 0xaa);
        assert_eq!(dst[13 + len], 0xaa);
    }

    #[test]
    fn memset_all_sizes_alignments_and_nt() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let sizes = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 95, 96, 127,
            128, 129, 191, 192, 255, 256, 257, 383, 384, 511, 512, 1023, 1024, 4095, 4096, 4097,
            8192, 16385, 65537,
        ];
        let mut buf = vec![0u8; 70000];
        for &len in &sizes {
            for &off in &[0usize, 1, 7, 15, 31, 32, 33, 63] {
                buf.fill(0xee);
                let val = 0x123456_00 | ((len ^ off ^ 0x5a) as i32 & 0xff);
                let byte = (val & 0xff) as u8;
                let ret = unsafe { larp_vcruntime_memset_avx2(buf.as_mut_ptr().add(off), val, len) };
                assert_eq!(ret, unsafe { buf.as_mut_ptr().add(off) });
                assert!(
                    buf[off..off + len].iter().all(|&b| b == byte),
                    "memset mismatch len={len} off={off}"
                );
                if off > 0 {
                    assert_eq!(buf[off - 1], 0xee, "memset underwrite len={len} off={off}");
                }
                assert_eq!(buf[off + len], 0xee, "memset overwrite len={len} off={off}");
            }
        }
        // Large NT path (>= 8 MiB)
        let big = 8 * 1024 * 1024 + 193;
        let mut big_buf = vec![0xcc_u8; big + 128];
        let ret = unsafe { larp_vcruntime_memset_avx2(big_buf.as_mut_ptr().add(19), 0x7f, big) };
        assert_eq!(ret, unsafe { big_buf.as_mut_ptr().add(19) });
        assert_eq!(big_buf[18], 0xcc);
        assert!(big_buf[19..19 + big].iter().all(|&b| b == 0x7f));
        assert_eq!(big_buf[19 + big], 0xcc);
    }
}
