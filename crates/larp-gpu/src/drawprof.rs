//! Low-overhead per-frame CPU recording profiler (`LARP_DRAW_PROF=1`).
//!
//! Zero allocations, lock-free atomics, and a single relaxed load when off.
//! Reports summed CPU thread milliseconds per frame (across recording threads)
//! alongside call counts every 5 seconds in `host.rs`.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::time::Instant;

const UNSET: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

static ENABLED: AtomicU8 = AtomicU8::new(UNSET);

#[inline(always)]
pub(crate) fn enabled() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        ON => true,
        OFF => false,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    let on = std::env::var("LARP_DRAW_PROF")
        .map(|v| matches!(v.trim(), "1" | "true" | "on" | "yes"))
        .unwrap_or(false);
    ENABLED.store(if on { ON } else { OFF }, Ordering::Relaxed);
    if on {
        tracing::info!("drawprof: lightweight CPU recording profiler enabled (LARP_DRAW_PROF=1)");
    }
    on
}

#[derive(Clone, Copy)]
pub(crate) enum Bucket {
    Setters = 0,
    DrawTotal = 1,
    Bind = 2,
    Tables = 3,
    Inputs = 4,
    D3dDraw = 5,
    CloseReset = 6,
    MutexLock = 7,
    BindSetup = 8,
    BindMemory = 9,
    BindUserData = 10,
    BindRoots = 11,
    TablesBuild = 12,
    TablesStand = 13,
    TablesPut = 14,
}

const COUNT: usize = 15;

static NS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
static CALLS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];

pub(crate) struct Guard {
    bucket: usize,
    start: Option<Instant>,
}

impl Drop for Guard {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(t0) = self.start {
            let dt = t0.elapsed().as_nanos() as u64;
            NS[self.bucket].fetch_add(dt, Ordering::Relaxed);
            CALLS[self.bucket].fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[inline(always)]
pub(crate) fn span(bucket: Bucket) -> Guard {
    if enabled() {
        Guard {
            bucket: bucket as usize,
            start: Some(Instant::now()),
        }
    } else {
        Guard {
            bucket: bucket as usize,
            start: None,
        }
    }
}

pub(crate) fn report(frames: f64) {
    if !enabled() || frames <= 0.0 {
        return;
    }
    let mut ms = [0.0f64; COUNT];
    let mut n = [0.0f64; COUNT];
    for i in 0..COUNT {
        let ns = NS[i].swap(0, Ordering::Relaxed);
        let c = CALLS[i].swap(0, Ordering::Relaxed);
        ms[i] = (ns as f64 / 1e6) / frames;
        n[i] = c as f64 / frames;
    }
    let rec_total = ms[Bucket::Setters as usize]
        + ms[Bucket::DrawTotal as usize]
        + ms[Bucket::CloseReset as usize];
    let bind_other = (ms[Bucket::Bind as usize] - ms[Bucket::Tables as usize]).max(0.0);
    let draw_other = (ms[Bucket::DrawTotal as usize]
        - ms[Bucket::Bind as usize]
        - ms[Bucket::Inputs as usize]
        - ms[Bucket::D3dDraw as usize])
        .max(0.0);
    let bind_setup = ms[Bucket::BindSetup as usize];
    let bind_memory = ms[Bucket::BindMemory as usize];
    let bind_userdata = ms[Bucket::BindUserData as usize];
    let bind_roots = ms[Bucket::BindRoots as usize];
    let bind_rem = (bind_other - bind_setup - bind_memory - bind_userdata - bind_roots).max(0.0);
    let tbl_build = ms[Bucket::TablesBuild as usize];
    let tbl_build_n = n[Bucket::TablesBuild as usize];
    let tbl_stand = ms[Bucket::TablesStand as usize];
    let tbl_stand_n = n[Bucket::TablesStand as usize];
    let tbl_put = ms[Bucket::TablesPut as usize];
    let tbl_put_n = n[Bucket::TablesPut as usize];
    tracing::info!(
        "drawprof (CPU-ms/frame summed across threads): rec_total={rec_total:.2} ms | \
         setters={:.2} ms ({:.0}/f) | \
         draw_total={:.2} ms ({:.0}/f) [bind={:.2} ({:.0}/f) (tables={:.2} [build={tbl_build:.2} ({tbl_build_n:.0}/f), stand={tbl_stand:.2} ({tbl_stand_n:.0}/f), put={tbl_put:.2} ({tbl_put_n:.0}/f)], other={bind_other:.2}: setup={bind_setup:.2}, mem={bind_memory:.2}, udata={bind_userdata:.2}, roots={bind_roots:.2}, rem={bind_rem:.2}), inputs={:.2}, d3d_draw={:.2} ({:.0}/f), other={draw_other:.2}] | \
         close_reset={:.2} ms ({:.0}/f) | mutex_lock={:.2} ms ({:.0}/f)",
        ms[Bucket::Setters as usize],
        n[Bucket::Setters as usize],
        ms[Bucket::DrawTotal as usize],
        n[Bucket::DrawTotal as usize],
        ms[Bucket::Bind as usize],
        n[Bucket::Bind as usize],
        ms[Bucket::Tables as usize],
        ms[Bucket::Inputs as usize],
        ms[Bucket::D3dDraw as usize],
        n[Bucket::D3dDraw as usize],
        ms[Bucket::CloseReset as usize],
        n[Bucket::CloseReset as usize],
        ms[Bucket::MutexLock as usize],
        n[Bucket::MutexLock as usize],
    );
}
