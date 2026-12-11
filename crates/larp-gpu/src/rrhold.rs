//! #214: DLSS Ray Reconstruction rides out frames it cannot run on, and DLSS
//! features are kept for a return to an earlier kind.
//!
//! A ray reconstruction context used to make its feature anew (Super
//! Resolution's, then Ray Reconstruction's again) for a single frame without
//! guides; each making holds the render thread for tens of ms (300 to 570 ms
//! frames in the report) and starts the history over.
//!
//! - `LARP_RR_HOLD=0` turns the hold off: up to [`HOLD_FRAMES`] frames running
//!   without guides or camera are evaluated by the running Ray Reconstruction
//!   feature on the last decoded guides and camera; only a longer run of them
//!   switches to Super Resolution.
//! - `LARP_DLSS_KEEP=0` turns the keep off: the feature a context replaces is
//!   kept (one, not on cards under 10 GB) and taken again when the context asks
//!   for its kind and sizes again.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Frames in a row a ray reconstruction context may run without its inputs
/// before Super Resolution takes over (half a second at 60 fps).
pub(crate) const HOLD_FRAMES: u32 = 30;

/// Whether the hold is on (by default).
pub(crate) fn hold_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_RR_HOLD").map_or(true, |v| v.trim() != "0"))
}

/// How many replaced features a context keeps: one, none on a small card or
/// with `LARP_DLSS_KEEP=0`.
pub(crate) fn keep_cap() -> usize {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("LARP_DLSS_KEEP").map_or(true, |v| v.trim() != "0"));
    cap(on, 16384)
}

fn cap(on: bool, own_mb: u32) -> usize {
    // Cards under 10 GB keep none.
    usize::from(on && own_mb >= 10_240)
}

/// Puts `item` in `kept`, holding at most `cap`; gives back what goes (the
/// oldest first), for the caller to drop outside its lock.
pub(crate) fn put<T>(kept: &mut Vec<T>, item: T, cap: usize) -> Vec<T> {
    kept.push(item);
    let over = kept.len().saturating_sub(cap);
    kept.drain(..over).collect()
}

/// A ray reconstruction context's run of frames without its inputs.
#[derive(Default)]
pub(crate) struct Hold {
    /// Frames in a row without guides or camera.
    misses: u32,
    /// The last ray reconstruction evaluation with fresh inputs went well
    /// and no switch came since: the feature's map holds a camera.
    live: bool,
}

/// What a frame without inputs does.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Missed {
    /// The running feature evaluates it on the last guides.
    Absorbed(u32),
    /// Super Resolution, after `n` frames held (0: none was).
    Switched(u32),
}

impl Hold {
    /// This frame's inputs are there.
    pub(crate) fn found(&mut self) {
        self.misses = 0;
    }

    /// A ray reconstruction evaluation on fresh inputs went well.
    pub(crate) fn evaluated(&mut self) {
        self.live = true;
    }

    /// A frame without inputs; `can`: the running feature fits it and the
    /// last guides are there.
    pub(crate) fn missed(&mut self, can: bool, on: bool) -> Missed {
        self.misses = self.misses.saturating_add(1);
        if on && can && self.live && self.misses <= HOLD_FRAMES {
            return Missed::Absorbed(self.misses);
        }
        let held = if self.live { self.misses - 1 } else { 0 };
        self.live = false;
        Missed::Switched(held)
    }
}

/// A frame held: an INFO line, at most one each 5 s, with how many since.
pub(crate) fn absorbed(why: &str, render: [u32; 2], output: [u32; 2], in_row: u32) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    let count = COUNT.fetch_add(1, Relaxed) + 1;
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed().as_secs() < 5) {
        return;
    }
    *last = Some(Instant::now());
    tracing::info!(
        render = format_args!("{}x{}", render[0], render[1]),
        output = format_args!("{}x{}", output[0], output[1]),
        in_row,
        since_start = count,
        "DLSS Ray Reconstruction: a frame without its inputs ({why}) runs on the last guides; the feature is kept \
         (LARP_RR_HOLD; said at most each 5 s)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_gap_is_held_a_long_one_switches() {
        let mut h = Hold::default();
        // Nothing evaluated yet: no camera on the map, so no hold.
        assert_eq!(h.missed(true, true), Missed::Switched(0));
        h.found();
        h.evaluated();
        assert_eq!(h.missed(true, true), Missed::Absorbed(1));
        h.found();
        for n in 1..=HOLD_FRAMES {
            assert_eq!(h.missed(true, true), Missed::Absorbed(n));
        }
        assert_eq!(h.missed(true, true), Missed::Switched(HOLD_FRAMES));
        // Switched: no hold until ray reconstruction ran again.
        assert_eq!(h.missed(true, true), Missed::Switched(0));
        h.found();
        assert_eq!(h.missed(true, true), Missed::Switched(0));
        h.found();
        h.evaluated();
        assert_eq!(h.missed(true, true), Missed::Absorbed(1));
    }

    #[test]
    fn no_hold_when_off_or_unable() {
        let mut h = Hold { misses: 0, live: true };
        assert_eq!(h.missed(true, false), Missed::Switched(0));
        let mut h = Hold { misses: 0, live: true };
        assert_eq!(h.missed(false, true), Missed::Switched(0));
    }

    #[test]
    fn kept_features_hold_the_cap() {
        let mut kept = Vec::new();
        assert_eq!(put(&mut kept, 1, 1), Vec::<i32>::new());
        assert_eq!(put(&mut kept, 2, 1), vec![1], "the oldest goes");
        assert_eq!(kept, vec![2]);
        assert_eq!(put(&mut kept, 3, 0), vec![2, 3], "a cap of 0 keeps none");
        assert!(kept.is_empty());
        assert_eq!(cap(true, 12 * 1024), 1);
        assert_eq!(cap(true, 8018), 0, "small card");
        assert_eq!(cap(true, 0), 0, "card not known");
        assert_eq!(cap(false, 16303), 0, "LARP_DLSS_KEEP=0");
    }
}
