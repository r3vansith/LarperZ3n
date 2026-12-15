//! `LARP_SKIP_EMPTY_WORK` (on by default; `=0` turns it off): a dispatch with
//! a zero group count, a mesh dispatch of no groups, a draw of no vertices,
//! indices or instances and an indirect execution of at most no commands return
//! at once in [`super::State`], before its pipeline, tables and barriers are
//! set for work the card would not do.
//!
//! Ported from Atlas Loom C52 / dlih 1.4.1 (GPL-3.0-or-later).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// What was left out: dispatch, mesh, draw, indirect.
pub(crate) const DISPATCH: usize = 0;
pub(crate) const MESH: usize = 1;
pub(crate) const DRAW: usize = 2;
pub(crate) const INDIRECT: usize = 3;
static EMPTY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether `LARP_SKIP_EMPTY_WORK` is on (on by default; `0` or `off` disables); logged once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on_by_default("LARP_SKIP_EMPTY_WORK");
        if on {
            tracing::info!("LARP_SKIP_EMPTY_WORK (on by default, =0 disables): calls with no work return before their state (Atlas C52)");
        }
        on
    })
}

/// Whether a call of `kind` with `empty` work is left out (counted).
#[inline]
pub(crate) fn skip(kind: usize, empty: bool) -> bool {
    if empty && on() {
        EMPTY[kind].fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}

/// The counts since the last line, per frame: every 30 s at most.
pub(crate) fn report(frames: f64) {
    if !on() {
        return;
    }
    static SPAN: std::sync::Mutex<Option<(std::time::Instant, f64)>> = std::sync::Mutex::new(None);
    let mut span = SPAN.lock().unwrap_or_else(|e| e.into_inner());
    let (since, total) = span.get_or_insert_with(|| (std::time::Instant::now(), 0.0));
    *total += frames;
    if since.elapsed().as_secs() < 30 {
        return;
    }
    let f = total.max(1.0);
    let [dispatches, mesh, draws, indirect] = EMPTY.each_ref().map(|v| v.swap(0, Ordering::Relaxed) as f64 / f);
    if dispatches + mesh + draws + indirect > 0.0 {
        tracing::info!(
            "LARP_SKIP_EMPTY_WORK per frame over the last 30 s: dispatches {dispatches:.1}, mesh {mesh:.1}, draws {draws:.1}, indirect {indirect:.1} left out"
        );
    }
    *span = None;
}
