//! Leaf `rdtsc` `QueryPerformanceCounter` override for
//! `api-ms-win-core-profile-*`, `kernel32.dll`, and `kernelbase.dll`.
//!
//! Profiling `game_scarlett_master.exe` under Proton on AMD Zen 3 (5800X3D)
//! showed Wine's `ntdll.dll!RtlQueryPerformanceCounter` taking ~0.29% of
//! total CPU (`263` call sites in the title) because Wine executes an
//! 8-register push/pop prologue, a 248-byte stack frame, and a serializing
//! `rdtscp` (draining the Zen 3 ROB for ~20.5 ns/call) on every call even
//! after `qpc_tsc_state` settles on the fast path.
//!
//! This override uses a zero-frame, zero-push leaf `rdtsc` assembly fast path
//! (~8.3 ns/call on Zen 3, 2.5x faster, matching native Windows's non-serializing
//! `rdtsc` QPC) backed by a single 64-byte cache line. During the first ~500 ms
//! of calls it forwards straight to the host `QueryPerformanceCounter` (zero
//! startup delay, no sleep) while calibrating an exact Q48 fixed-point
//! `TSC -> QPC` scale factor with `rdtscp` brackets and verifying linearity
//! against a midpoint sample. Once calibrated, it matches the host QPC epoch
//! and frequency without drift and never mutates its parameters again.
//!
//! Falls back permanently to host `QueryPerformanceCounter` if the CPU lacks
//! invariant TSC / `rdtscp`, if the host clock fails the linearity check, or
//! if `LARP_FAST_QPC=0` (or `off`) is set.

use crate::HleModule;

#[cfg(target_arch = "x86_64")]
mod fast {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use windows_sys::Win32::System::Performance::{
        QueryPerformanceCounter as host_qpc, QueryPerformanceFrequency as host_qpf,
    };

    const STATE_UNINIT: u32 = 0;
    const STATE_WARMUP: u32 = 1;
    const STATE_FAST: u32 = 2;
    const STATE_DISABLED: u32 = 3;

    #[repr(C, align(64))]
    pub struct QpcHot {
        state: AtomicU32, // +0
        _pad: u32,        // +4
        base_tsc: u64,    // +8
        mult_q48: u64,    // +16: round((freq << 48) / tsc_hz)
        base_qpc: u64,    // +24
    }

    #[unsafe(no_mangle)]
    pub static mut LARP_QPC_HOT: QpcHot = QpcHot {
        state: AtomicU32::new(STATE_UNINIT),
        _pad: 0,
        base_tsc: 0,
        mult_q48: 0,
        base_qpc: 0,
    };

    struct WarmupData {
        freq: u64,
        t0_tsc: u64,
        t0_qpc: u64,
        mid_tsc: u64,
        mid_qpc: u64,
        have_mid: bool,
    }

    static WARMUP_LOCK: AtomicBool = AtomicBool::new(false);
    static mut WARMUP: WarmupData = WarmupData {
        freq: 0,
        t0_tsc: 0,
        t0_qpc: 0,
        mid_tsc: 0,
        mid_qpc: 0,
        have_mid: false,
    };

    std::arch::global_asm!(
        ".section .text,\"xr\"",
        ".p2align 4",
        ".globl larp_fast_qpc",
        ".def larp_fast_qpc; .scl 2; .type 32; .endef",
        ".seh_proc larp_fast_qpc",
        "larp_fast_qpc:",
        ".seh_endprologue",
        // Win64 ABI: rcx = out (*mut i64), returns eax = 1.
        // Uses only volatile registers (rax, rdx, r10), zero stack frame,
        // and non-serializing `rdtsc` (matching Windows's KUSER_SHARED_DATA QPC).
        "lea r10, [rip + LARP_QPC_HOT]",
        "cmp dword ptr [r10], 2",
        "jne 1f",
        "rdtsc",
        "shl rdx, 32",
        "or rax, rdx",
        "sub rax, qword ptr [r10 + 8]",
        "js 1f",
        "mul qword ptr [r10 + 16]",
        "shrd rax, rdx, 48",
        "add rax, qword ptr [r10 + 24]",
        "mov qword ptr [rcx], rax",
        "mov eax, 1",
        "ret",
        "1:",
        "jmp larp_qpc_slow",
        ".seh_endproc",
    );

    unsafe extern "win64" {
        pub fn larp_fast_qpc(out: *mut i64) -> i32;
    }

    #[inline(always)]
    fn read_rdtscp() -> u64 {
        let mut aux = 0u32;
        unsafe { std::arch::x86_64::__rdtscp(&mut aux) }
    }

    /// Samples `(tsc_before, tsc_mid, qpc)` taking the tightest bracket of 4
    /// host QPC calls to reject OS preemption jitter.
    fn sample_pair() -> Option<(u64, u64, u64)> {
        let mut best_span = u64::MAX;
        let mut best = None;
        for _ in 0..4 {
            let mut q = 0i64;
            let t0 = read_rdtscp();
            let ok = unsafe { host_qpc(&mut q) };
            let t1 = read_rdtscp();
            if ok == 0 || q < 0 {
                return None;
            }
            let span = t1.wrapping_sub(t0);
            if span < best_span {
                best_span = span;
                let mid = t0.wrapping_add(span >> 1);
                best = Some((t0, mid, q as u64));
            }
        }
        best
    }

    #[cold]
    #[inline(never)]
    #[unsafe(no_mangle)]
    pub unsafe extern "win64" fn larp_qpc_slow(out: *mut i64) -> i32 {
        let ok = unsafe { host_qpc(out) };
        if ok == 0 {
            return 0;
        }
        let st = unsafe { (&*(&raw const LARP_QPC_HOT)).state.load(Ordering::Acquire) };
        if st >= STATE_FAST {
            return ok;
        }
        // Non-blocking try-lock: concurrent callers during the 500 ms warmup
        // never wait on calibration and simply return the host QPC value.
        if WARMUP_LOCK
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return ok;
        }

        let hot = &raw mut LARP_QPC_HOT;
        let cur = unsafe { (*hot).state.load(Ordering::Relaxed) };
        if cur == STATE_UNINIT {
            let mut freq = 0i64;
            if unsafe { host_qpf(&mut freq) } == 0 || freq <= 0 {
                unsafe { (*hot).state.store(STATE_DISABLED, Ordering::Release) };
            } else if let Some((_, mid_tsc, qpc)) = sample_pair() {
                unsafe {
                    let w = &raw mut WARMUP;
                    (*w).freq = freq as u64;
                    (*w).t0_tsc = mid_tsc;
                    (*w).t0_qpc = qpc;
                    (*w).have_mid = false;
                    (*hot).state.store(STATE_WARMUP, Ordering::Release);
                }
            }
        } else if cur == STATE_WARMUP {
            let qpc_now = unsafe { *out } as u64;
            let w = &raw mut WARMUP;
            let freq = unsafe { (*w).freq };
            let t0_qpc = unsafe { (*w).t0_qpc };
            let elapsed = qpc_now.saturating_sub(t0_qpc);

            // Capture a midpoint check around ~150 ms.
            if !unsafe { (*w).have_mid } && elapsed >= freq / 7 {
                if let Some((_, mid_tsc, mid_qpc)) = sample_pair() {
                    unsafe {
                        (*w).mid_tsc = mid_tsc;
                        (*w).mid_qpc = mid_qpc;
                        (*w).have_mid = true;
                    }
                }
            } else if elapsed >= freq / 2 {
                // ~500 ms span: calibrate Q48 multiplier and validate linearity.
                let mut activate = false;
                if let Some((t_before, mid_tsc, qpc)) = sample_pair() {
                    let t0_tsc = unsafe { (*w).t0_tsc };
                    let dtsc = mid_tsc.wrapping_sub(t0_tsc);
                    let dqpc = qpc.saturating_sub(t0_qpc);
                    if dtsc > 0 && dqpc > 0 {
                        // Sanity-check TSC frequency lies within [500 MHz, 20 GHz]
                        // and exceeds QPC frequency (so mult_q48 < 2^48).
                        let tsc_hz = (dtsc as u128 * freq as u128) / (dqpc as u128);
                        if (500_000_000..=20_000_000_000).contains(&tsc_hz)
                            && tsc_hz > freq as u128
                        {
                            let mult_q48 =
                                (((dqpc as u128) << 48) + (dtsc as u128 / 2)) / (dtsc as u128);
                            if mult_q48 > 0 && mult_q48 < (1u128 << 48) {
                                // Validate against the midpoint sample (must agree within 250 us).
                                let mut linear = true;
                                if unsafe { (*w).have_mid } {
                                    let m_dtsc = unsafe { (*w).mid_tsc }.wrapping_sub(t0_tsc);
                                    let pred = t0_qpc
                                        + (((m_dtsc as u128) * mult_q48) >> 48) as u64;
                                    let actual = unsafe { (*w).mid_qpc };
                                    let err = pred.abs_diff(actual);
                                    if err > freq / 4000 {
                                        linear = false;
                                    }
                                }
                                if linear {
                                    unsafe {
                                        (*hot).base_tsc = t_before;
                                        (*hot).mult_q48 = mult_q48 as u64;
                                        (*hot).base_qpc = qpc;
                                        (*hot).state.store(STATE_FAST, Ordering::Release);
                                    }
                                    activate = true;
                                }
                            }
                        }
                    }
                }
                if !activate {
                    unsafe { (*hot).state.store(STATE_DISABLED, Ordering::Release) };
                }
            }
        }

        WARMUP_LOCK.store(false, Ordering::Release);
        ok
    }

    pub fn cpu_supported() -> bool {
        let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
        if max_ext < 0x8000_0007 {
            return false;
        }
        let ext1 = std::arch::x86_64::__cpuid(0x8000_0001);
        let ext7 = std::arch::x86_64::__cpuid(0x8000_0007);
        let has_rdtscp = (ext1.edx & (1 << 27)) != 0;
        let has_invariant_tsc = (ext7.edx & (1 << 8)) != 0;
        has_rdtscp && has_invariant_tsc
    }
}

fn enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !fast::cpu_supported() {
            return false;
        }
        !std::env::var("LARP_FAST_QPC")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub fn module() -> HleModule {
    #[cfg(target_arch = "x86_64")]
    let exports = if enabled() {
        vec![crate::HleExport {
            name: "QueryPerformanceCounter",
            address: fast::larp_fast_qpc as *const () as usize,
        }]
    } else {
        Vec::new()
    };
    #[cfg(not(target_arch = "x86_64"))]
    let exports = Vec::new();
    HleModule {
        name: "qpc",
        dlls: &["api-ms-win-core-profile-*", "kernel32.dll", "kernelbase.dll"],
        exports,
    }
}
