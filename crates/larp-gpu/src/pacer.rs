//! Native GPU-aware frame pacer (`LARP_GPU_PACER`, on by default).
//!
//! Combines:
//! 1. High-resolution hybrid wait (`CreateWaitableTimerExW` + QPC spin-wait
//!    for the final ~1 ms) to eliminate Windows `std::thread::sleep` jitter.
//! 2. DXGI waitable swap chain backpressure (`DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`,
//!    max latency = 2 frames) when no external/FG pacer is active.
//! 3. Automatic bypass whenever DLSS-FG / PUNKSCALER FlipMeter or Streamline FG
//!    is active so we never fight the proxy's own pacer.

use std::cell::Cell;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, CreateWaitableTimerW,
    SetWaitableTimer, TIMER_ALL_ACCESS, WaitForSingleObject, WaitForSingleObjectEx,
};

/// Spin-wait margin at the end of a timed wait (1 ms).
const SPIN_MARGIN: Duration = Duration::from_micros(1_000);

/// Maximum wait on the swap chain's frame latency object (bounded to avoid
/// stalling on minimize / alt-tab / occluded windows).
const SWAPCHAIN_WAIT_MS: u32 = 100;

/// Whether `LARP_GPU_PACER` is enabled (on by default; set `LARP_GPU_PACER=0`
/// to fall back to stock `std::thread::sleep` and non-waitable swap chain).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on_by_default("LARP_GPU_PACER");
        tracing::info!(enabled = on, "gpu pacer: LARP_GPU_PACER");
        on
    })
}

/// True when an external or FG frame pacer (PUNKSCALER / DLSS-FG / Streamline FG)
/// is actively pacing presentation.
pub(crate) fn bypass_for_fg() -> bool {
    crate::dlssfg::running().is_some() || crate::slfg::live()
}

/// True when LarperZen's native GPU-aware swapchain wait should run.
pub(crate) fn active() -> bool {
    enabled() && !bypass_for_fg()
}

/// Owned Win32 waitable handle from `IDXGISwapChain2::GetFrameLatencyWaitableObject`.
pub(crate) struct WaitableHandle(HANDLE);

// SAFETY: DXGI frame-latency waitable handles are kernel event objects safe to
// move across threads; `Presenter` is held behind a mutex.
unsafe impl Send for WaitableHandle {}
unsafe impl Sync for WaitableHandle {}

impl WaitableHandle {
    /// Wrap a non-null handle returned by `GetFrameLatencyWaitableObject`.
    pub(crate) fn from_raw(handle: HANDLE) -> Option<Self> {
        if handle.is_invalid() || handle.0.is_null() {
            None
        } else {
            Some(Self(handle))
        }
    }

    /// Wait up to `SWAPCHAIN_WAIT_MS` for a back buffer slot to become ready.
    pub(crate) fn wait(&self) {
        // SAFETY: `self.0` is a valid waitable kernel handle owned by `Self`.
        let _ = unsafe { WaitForSingleObjectEx(self.0, SWAPCHAIN_WAIT_MS, false) };
    }
}

impl Drop for WaitableHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() && !self.0.0.is_null() {
            // SAFETY: `self.0` is owned by `Self` and closed once on drop.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

struct ThreadTimer(HANDLE);

impl ThreadTimer {
    fn new() -> Option<Self> {
        // SAFETY: creating an anonymous high-resolution waitable timer for the
        // current thread; falls back to standard timer if unsupported.
        let handle = unsafe {
            CreateWaitableTimerExW(
                None,
                None,
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS.0,
            )
        }
        .or_else(|_| unsafe { CreateWaitableTimerW(None, false, None) })
        .ok()?;
        if handle.is_invalid() || handle.0.is_null() {
            None
        } else {
            Some(Self(handle))
        }
    }
}

impl Drop for ThreadTimer {
    fn drop(&mut self) {
        if !self.0.is_invalid() && !self.0.0.is_null() {
            // SAFETY: handle owned by `ThreadTimer`.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

thread_local! {
    static THREAD_TIMER: Cell<Option<HANDLE>> = const { Cell::new(None) };
    static THREAD_TIMER_OWNER: std::cell::RefCell<Option<ThreadTimer>> = const { std::cell::RefCell::new(None) };
}

fn thread_timer_handle() -> Option<HANDLE> {
    if let Some(h) = THREAD_TIMER.get() {
        return Some(h);
    }
    let timer = ThreadTimer::new()?;
    let raw = timer.0;
    THREAD_TIMER.set(Some(raw));
    THREAD_TIMER_OWNER.with(|slot| {
        *slot.borrow_mut() = Some(timer);
    });
    Some(raw)
}

/// Sleep for `duration` using the hybrid high-res waitable timer + QPC spin-wait
/// when `LARP_GPU_PACER` is enabled; falls back to `std::thread::sleep` otherwise.
pub(crate) fn sleep_precise(duration: Duration) {
    if duration.is_zero() {
        return;
    }
    if !enabled() {
        std::thread::sleep(duration);
        return;
    }
    let deadline = Instant::now() + duration;
    if duration > SPIN_MARGIN
        && let Some(timer) = thread_timer_handle()
    {
        let os_wait = duration - SPIN_MARGIN;
        // Negative 100-nanosecond intervals indicate a relative wait.
        let ticks_100ns = -((os_wait.as_nanos() / 100).max(1) as i64);
        // SAFETY: `timer` is a valid waitable timer handle for this thread.
        let armed = unsafe { SetWaitableTimer(timer, &ticks_100ns, 0, None, None, false) };
        if armed.is_ok() {
            let max_ms = (os_wait.as_millis() as u32).saturating_add(20);
            // SAFETY: valid waitable timer handle.
            let _ = unsafe { WaitForSingleObject(timer, max_ms) } == WAIT_OBJECT_0;
        }
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_duration_returns_immediately() {
        let start = Instant::now();
        sleep_precise(Duration::ZERO);
        assert!(start.elapsed() < Duration::from_millis(5));
    }

    #[test]
    fn hybrid_sleep_meets_deadline_without_gross_overshoot() {
        let target = Duration::from_millis(4);
        let start = Instant::now();
        sleep_precise(target);
        let elapsed = start.elapsed();
        assert!(elapsed >= target, "slept too little: {elapsed:?}");
        assert!(elapsed < Duration::from_millis(12), "overshoot too high: {elapsed:?}");
    }
}
