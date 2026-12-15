//! Loom: the Atlas package's intra-queue barrier narrowing on the title's own
//! barriers (GPL-3.0-or-later), each behind its own switch.
//! `LARP_COMPUTE_CHAIN_TEX` (which brings the chain with it) and
//! `LARP_SYNC_AFTER_COMPUTE` are on by default (`=0` turns each off);
//! `LARP_COMPUTE_CHAIN` alone and `LARP_BARRIER_COALESCE` stay opt-in (`=1`).
//!
//! - `LARP_COMPUTE_CHAIN=1` (C27): a title barrier inside a **compute chain**
//!   waits for compute work only. A chain starts at a title call one of whose
//!   global entries orders all work (level 2) or all shading (level 1) before
//!   it for the same after it, and ends at anything but a compute dispatch: a
//!   draw, copy, clear, resolve, query, value write or wait, a wait of the
//!   layer's own, layer work in the list, the list's close ([`work`]).
//! - `LARP_COMPUTE_CHAIN_TEX` (C32, C33, default on): the chain's narrowing on
//!   texture entries too, when their layout before is one compute can use
//!   ([`narrow_textures_to_compute`]); such entries keep the chain going, and
//!   a call with a broad global entry starts one even beside texture entries.
//! - `LARP_BARRIER_COALESCE=1` (C34): back-to-back title barrier calls with
//!   nothing between them go to the host as one `Barrier` call (identical
//!   global entries once), split before a second entry on the same texture.
//! - `LARP_SYNC_AFTER_COMPUTE` (C41, C42, default on): title barriers recorded
//!   right before a compute dispatch have a shading-only SyncAfter narrowed to
//!   compute shading ([`narrow_sync_after_for_dispatch`]); the graphics side's
//!   wait is recorded before the list's next work that is not a dispatch (one
//!   `COMPUTE_SHADING -> ALL_SHADING` barrier), never on a compute list.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};

use super::{
    ACCESS_COMMON, ACCESS_CONSTANT_BUFFER, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, Global, LAYOUT_COMMON,
    LAYOUT_DIRECT_GENERIC_READ, LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS, SYNC_ALL,
    SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY, Texture,
};
use crate::host::HostList;

fn switch_opt_in(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
}

fn switch_default_on(name: &str) -> bool {
    !matches!(
        std::env::var(name).ok().as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// `LARP_COMPUTE_CHAIN=1` (C27).
fn compute_chain() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_opt_in("LARP_COMPUTE_CHAIN"))
}

/// `LARP_COMPUTE_CHAIN_TEX` (C32, C33; the chain itself comes with it): on unless `=0`.
fn compute_chain_tex() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_default_on("LARP_COMPUTE_CHAIN_TEX"))
}

/// `LARP_BARRIER_COALESCE=1` (C34).
fn barrier_coalesce() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_opt_in("LARP_BARRIER_COALESCE"))
}

/// `LARP_SYNC_AFTER_COMPUTE` (C41, C42): on unless `=0`.
fn sync_after_compute() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_default_on("LARP_SYNC_AFTER_COMPUTE"))
}

/// `LARP_SYNC_AFTER_GUARD` (dlih 1.4.2): on unless `=0`.
/// [`narrow_sync_after_for_dispatch`] narrows only entries that wait for
/// compute's unordered writes so graphics shaders never lose a wait on a
/// render-target, depth, or copy write when a compute pass runs in between.
fn sync_after_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_default_on("LARP_SYNC_AFTER_GUARD"))
}

/// Whether any of the four is on (read once; logged once).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let loom = compute_chain() || compute_chain_tex() || barrier_coalesce() || sync_after_compute();
        if loom {
            tracing::info!(
                compute_chain = compute_chain(),
                compute_chain_tex = compute_chain_tex(),
                barrier_coalesce = barrier_coalesce(),
                sync_after_compute = sync_after_compute(),
                deep_barriers = super::deep::on(),
                "barriers: intra-queue Loom active (LARP_COMPUTE_CHAIN_TEX, LARP_SYNC_AFTER_COMPUTE, LARP_DEEP_BARRIERS on by default; =0 disables)"
            );
        }
        loom
    })
}

/// Shading stages: vertex, pixel, compute, all shading, non-pixel.
const SYNC_SHADING: u32 = 0x8 | 0x10 | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | 0x2000;
/// What a SyncBefore names to wait for compute: all, compute, all shading, non-pixel.
const SYNC_HAS_COMPUTE: u32 = SYNC_ALL | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | 0x2000;
/// Accesses a compute stage can have: constant, unordered, shader read.
const ACCESS_COMPUTE: u32 = ACCESS_CONSTANT_BUFFER | ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE;
/// All work or all shading.
const BROAD: u32 = SYNC_ALL | SYNC_ALL_SHADING;

/// A host list's Loom state.
#[derive(Default)]
pub(crate) struct ListState {
    /// The compute chain's level: 0 none, 1 since an all-shading barrier, 2 since an all-work one.
    chain: AtomicU8,
    pending: Mutex<PendingBarriers>,
    has_pending: AtomicBool,
    /// A graphics-side wait is owed before the next work that is not a dispatch.
    has_deferred_gfx: AtomicBool,
    /// Cached `D3D12_COMMAND_LIST_TYPE_COMPUTE` (0 = unknown, 1 = direct, 2 = compute)
    /// to avoid calling `ID3D12GraphicsCommandList::GetType` ~4,500x/frame on CPU.
    list_kind: AtomicU8,
}

/// Title barrier entries buffered on a host list until its next command.
#[derive(Default)]
struct PendingBarriers {
    globals: Vec<Global>,
    textures: Vec<Texture>,
    calls: u32,
    /// A graphics-side wait is owed for entries whose SyncAfter was narrowed:
    /// their accesses after, `None` for none owed, `Some(ACCESS_COMMON)` when
    /// one of them names any access.
    owed: Option<u32>,
}

// SAFETY: the textures named are held by the list until its reset
// (`HostList::stated`), and the buffer is emptied at the list's open.
unsafe impl Send for PendingBarriers {}

impl PendingBarriers {
    fn clear_pending(&mut self) {
        self.globals.clear();
        self.textures.clear();
        self.calls = 0;
    }

    /// Whether any of `incoming` names a texture already buffered.
    fn conflicts_texture(&self, incoming: &[Texture]) -> bool {
        !self.textures.is_empty() && incoming.iter().any(|t| self.textures.iter().any(|p| p.resource == t.resource))
    }

    /// Appends `globals` (subsumed or deduplicated) and `textures`.
    fn push(&mut self, globals: &[Global], textures: &[Texture]) {
        let deep = super::deep::on();
        for &g in globals {
            if deep {
                super::deep::push(&mut self.globals, g);
            } else if !self.globals.iter().any(|p| p.sync == g.sync && p.access == g.access) {
                self.globals.push(g);
            }
        }
        self.textures.extend_from_slice(textures);
        self.calls += 1;
    }

    /// Records what is buffered into `list` (counted).
    fn record(&mut self, list: &HostList) {
        if super::deep::on() {
            super::deep::subsume(&mut self.globals);
        }
        if !self.globals.is_empty() || !self.textures.is_empty() {
            super::record(&list.list7, &self.globals, &self.textures);
            if self.calls > 1 {
                count(C_COALESCED, u64::from(self.calls - 1));
            }
        }
        self.clear_pending();
    }
}

const C_CHAIN_CALLS: usize = 0;
const C_CHAIN_ENTRIES: usize = 1;
const C_COALESCED: usize = 2;
const C_SYNC_AFTER: usize = 3;
const C_DEFERRED: usize = 4;
const C_TITLE_CALLS: usize = 5;
static C: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

#[inline]
fn count(i: usize, n: u64) {
    if n != 0 {
        C[i].fetch_add(n, Relaxed);
    }
}

/// The list was opened: nothing chained, buffered or owed.
pub(crate) fn opened(list: &HostList) {
    if !on() {
        return;
    }
    let s = &list.loom;
    s.chain.store(0, Relaxed);
    s.has_pending.store(false, Relaxed);
    s.has_deferred_gfx.store(false, Relaxed);
    let mut p = s.pending.lock().unwrap_or_else(|e| e.into_inner());
    p.clear_pending();
    p.owed = None;
}

/// Work that is not a compute dispatch is about to be recorded into `list`
/// (or the list closes): the chain ends, buffered barriers and an owed
/// graphics-side wait are recorded first.
#[inline]
pub(crate) fn work(list: &HostList) {
    if !on() {
        return;
    }
    list.loom.chain.store(0, Relaxed);
    flush(list);
}

/// Buffered barriers and an owed graphics-side wait are recorded now (the
/// chain stays): before a barrier of the layer's own in the same call.
#[inline]
pub(crate) fn flush(list: &HostList) {
    if !on() {
        return;
    }
    let s = &list.loom;
    if !s.has_pending.load(Relaxed) && !s.has_deferred_gfx.load(Relaxed) {
        return;
    }
    flush_slow(list);
}

/// A compute dispatch is about to be recorded into `list`: buffered barriers
/// are recorded, their shading-only SyncAfter narrowed to compute with
/// `LARP_SYNC_AFTER_COMPUTE`.
#[inline]
pub(crate) fn dispatch(list: &HostList) {
    if !on() {
        return;
    }
    if !list.loom.has_pending.load(Relaxed) {
        return;
    }
    flush_dispatch_slow(list);
}

#[cold]
fn flush_slow(list: &HostList) {
    let s = &list.loom;
    let mut p = s.pending.lock().unwrap_or_else(|e| e.into_inner());
    s.has_pending.store(false, Relaxed);
    s.has_deferred_gfx.store(false, Relaxed);
    if let Some(owed) = p.owed.take() {
        let access = if owed == ACCESS_COMMON { [ACCESS_COMMON, ACCESS_COMMON] } else { [ACCESS_UNORDERED_ACCESS, owed] };
        let covered = p.globals.iter().any(|e| {
            e.sync[0] & SYNC_HAS_COMPUTE != 0
                && e.sync[1] & BROAD != 0
                && (e.access[1] == ACCESS_COMMON || e.access[1] & owed == owed)
        });
        if !covered {
            p.globals.push(Global { sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], access });
            count(C_DEFERRED, 1);
        }
    }
    p.record(list);
}

#[cold]
fn flush_dispatch_slow(list: &HostList) {
    let s = &list.loom;
    let mut p = s.pending.lock().unwrap_or_else(|e| e.into_inner());
    s.has_pending.store(false, Relaxed);
    if sync_after_compute() && (!p.globals.is_empty() || !p.textures.is_empty()) {
        let pb = &mut *p;
        let (n, deferred) = narrow_sync_after_for_dispatch(&mut pb.globals, &mut pb.textures, sync_after_guard());
        if n > 0 {
            count(C_SYNC_AFTER, u64::from(n));
            // A compute list has no graphics stages: no graphics-side wait is owed there.
            let compute_list = match s.list_kind.load(Relaxed) {
                1 => false,
                2 => true,
                _ => {
                    // SAFETY: an open list of ours.
                    let is_compute = unsafe { list.list.GetType() }
                        == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
                    s.list_kind.store(if is_compute { 2 } else { 1 }, Relaxed);
                    is_compute
                }
            };
            if !compute_list {
                pb.owed = Some(match (pb.owed, deferred) {
                    (Some(ACCESS_COMMON), _) | (_, None) => ACCESS_COMMON,
                    (Some(a), Some(d)) => a | d,
                    (None, Some(d)) => d,
                });
                s.has_deferred_gfx.store(true, Relaxed);
            }
        }
    }
    p.record(list);
}

/// A title barrier call's entries `kept` and `textures` (read, widened, about
/// to be recorded into `list`); `twins` whether depth twins are copied
/// around it. Narrows them inside a compute chain and keeps the chain; with
/// buffering on, buffers them and returns true (recorded later). False: the
/// caller records them now (narrowed or not).
pub(crate) fn title(list: &HostList, kept: &mut [Global], textures: &mut [Texture], twins: bool) -> bool {
    if !on() {
        return false;
    }
    count(C_TITLE_CALLS, 1);
    if twins {
        work(list);
        return false;
    }
    let s = &list.loom;
    let chain_tex = compute_chain_tex();
    if compute_chain() || chain_tex {
        let start = kept.iter().map(|g| entry_level(g.sync)).max().unwrap_or(0);
        let all_compute_tex = textures.iter().all(|t| compute_layout(t.layout[0]));
        let level = s.chain.load(Relaxed);
        if level > 0 && (textures.is_empty() || (chain_tex && all_compute_tex)) {
            let mut n = narrow_to_compute(kept, level);
            if chain_tex {
                n += narrow_textures_to_compute(textures, level);
            }
            count(C_CHAIN_CALLS, u64::from(n > 0));
            count(C_CHAIN_ENTRIES, u64::from(n));
        }
        if !textures.is_empty() && !(chain_tex && all_compute_tex) {
            s.chain.store(0, Relaxed);
        }
        let can_start = if chain_tex { start > 0 } else { start > 0 && textures.is_empty() };
        if can_start {
            s.chain.store(start, Relaxed);
        }
    }
    if !(barrier_coalesce() || sync_after_compute()) {
        return false;
    }
    let mut p = s.pending.lock().unwrap_or_else(|e| e.into_inner());
    if p.conflicts_texture(textures) {
        p.record(list);
    }
    p.push(kept, textures);
    s.has_pending.store(true, Relaxed);
    true
}

/// The chain a global entry of syncs `sync` starts: 2 all work before for all
/// work after, 1 all shading (or all) on both sides, else 0.
fn entry_level(sync: [u32; 2]) -> u8 {
    if sync[0] & SYNC_ALL != 0 && sync[1] & SYNC_ALL != 0 {
        2
    } else if sync[0] & BROAD != 0 && sync[1] & BROAD != 0 {
        1
    } else {
        0
    }
}

/// Inside a compute chain of `level`: each global entry whose SyncBefore names
/// more than compute shading (compute among it), whose AccessBefore a compute
/// stage can have, and, in a level-1 chain, whose syncs name shading stages
/// only, gets SyncBefore COMPUTE_SHADING. How many changed.
fn narrow_to_compute(kept: &mut [Global], level: u8) -> u32 {
    let mut n = 0;
    for g in kept.iter_mut() {
        let [before, after] = g.sync;
        let wider = before & !SYNC_COMPUTE_SHADING != 0 && before & SYNC_HAS_COMPUTE != 0;
        let access = g.access[0] & !ACCESS_COMPUTE == 0;
        let covered = level >= 2 || (level == 1 && before & !SYNC_SHADING == 0 && after & !SYNC_SHADING == 0);
        if wider && access && covered {
            g.sync[0] = SYNC_COMPUTE_SHADING;
            n += 1;
        }
    }
    n
}

/// Texture layouts compute can use (never a target, depth, copy or resolve one).
fn compute_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_COMMON | LAYOUT_GENERIC_READ | LAYOUT_UNORDERED_ACCESS | LAYOUT_SHADER_RESOURCE | LAYOUT_DIRECT_GENERIC_READ
    )
}

/// [`narrow_to_compute`] for texture entries whose layout before compute can
/// use, the host's added SYNC_COPY on a GENERIC_READ transition allowed after.
fn narrow_textures_to_compute(textures: &mut [Texture], level: u8) -> u32 {
    let mut n = 0;
    for t in textures.iter_mut() {
        let [before, after] = t.sync;
        let wider = before & !SYNC_COMPUTE_SHADING != 0 && before & SYNC_HAS_COMPUTE != 0;
        let access = t.access[0] & !ACCESS_COMPUTE == 0;
        let layout = compute_layout(t.layout[0]);
        let after_ok = (after & !SYNC_SHADING == 0)
            || (t.layout[1] == LAYOUT_GENERIC_READ && after & !(SYNC_SHADING | SYNC_COPY) == 0);
        let covered = level >= 2 || (level == 1 && before & !SYNC_SHADING == 0 && after_ok);
        if wider && access && layout && covered {
            t.sync[0] = SYNC_COMPUTE_SHADING;
            n += 1;
        }
    }
    n
}

/// Right before a compute dispatch: entries whose SyncAfter names shading
/// stages only, more than compute, with an access after compute can have,
/// get SyncAfter COMPUTE_SHADING (texture entries only into a layout compute
/// uses). How many changed, and their accesses after (the owed wait's;
/// `None` when one of them names any access, `ACCESS_COMMON`).
///
/// With `guard` (`LARP_SYNC_AFTER_GUARD`, on by default), only entries whose
/// before-side is compute's unordered writes alone are narrowed, so graphics
/// shaders never lose a wait on a render-target, depth, or copy write.
fn narrow_sync_after_for_dispatch(
    globals: &mut [Global],
    textures: &mut [Texture],
    guard: bool,
) -> (u32, Option<u32>) {
    let narrows = |after: u32, access: u32| {
        after & !SYNC_COMPUTE_SHADING != 0
            && after & SYNC_HAS_COMPUTE != 0
            && after & !SYNC_SHADING == 0
            && (access == ACCESS_COMMON || access & !ACCESS_COMPUTE == 0)
    };
    let (mut n, mut deferred, mut any) = (0u32, 0u32, false);
    for g in globals.iter_mut() {
        if guard && !(g.sync[0] == SYNC_COMPUTE_SHADING && matches!(g.access[0], ACCESS_UNORDERED_ACCESS | ACCESS_COMMON))
        {
            continue;
        }
        if narrows(g.sync[1], g.access[1]) {
            g.sync[1] = SYNC_COMPUTE_SHADING;
            deferred |= g.access[1];
            any |= g.access[1] == ACCESS_COMMON;
            n += 1;
        }
    }
    for t in textures.iter_mut() {
        if guard
            && !(t.sync[0] == SYNC_COMPUTE_SHADING
                && t.access[0] == ACCESS_UNORDERED_ACCESS
                && t.layout[0] == LAYOUT_UNORDERED_ACCESS)
        {
            continue;
        }
        if narrows(t.sync[1], t.access[1]) && compute_layout(t.layout[1]) {
            t.sync[1] = SYNC_COMPUTE_SHADING;
            deferred |= t.access[1];
            any |= t.access[1] == ACCESS_COMMON;
            n += 1;
        } else if super::deep::on()
            && let Some(owed) = super::deep::narrow_generic_read(t, SYNC_SHADING, SYNC_HAS_COMPUTE, ACCESS_COMPUTE)
        {
            deferred |= owed;
            n += 1;
        }
    }
    (n, (!any).then_some(deferred))
}

/// Once a frame-summary period: every 30 s while on, log what Loom did per frame.
pub(crate) fn second(frames: f64) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static FRAMES: Mutex<f64> = Mutex::new(0.0);
    if !on() {
        return;
    }
    let total = {
        let mut f = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        *f += frames;
        *f
    };
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let t = last.get_or_insert_with(std::time::Instant::now);
        if t.elapsed() < std::time::Duration::from_secs(30) {
            return;
        }
        *t = std::time::Instant::now();
    }
    *FRAMES.lock().unwrap_or_else(|e| e.into_inner()) = 0.0;
    let per = |i: usize| C[i].swap(0, Relaxed) as f64 / total.max(1.0);
    let [calls, chain_calls, chain_entries, coalesced, sync_after, deferred] =
        [C_TITLE_CALLS, C_CHAIN_CALLS, C_CHAIN_ENTRIES, C_COALESCED, C_SYNC_AFTER, C_DEFERRED].map(per);
    tracing::info!(
        title_calls = format_args!("{calls:.0}"),
        chain_narrowed_calls = format_args!("{chain_calls:.1}"),
        chain_narrowed_entries = format_args!("{chain_entries:.1}"),
        coalesced_calls = format_args!("{coalesced:.1}"),
        sync_after_narrowed = format_args!("{sync_after:.1}"),
        graphics_waits_owed = format_args!("{deferred:.1}"),
        "barriers: Loom per frame over the last 30 s"
    );
}

#[cfg(test)]
mod tests {
    use super::super::{ACCESS_COPY_DEST, ACCESS_INDIRECT_ARGUMENT, LAYOUT_RENDER_TARGET, SYNC_EXECUTE_INDIRECT};
    use super::*;

    fn tex(sync: [u32; 2], access: [u32; 2], layout: [u32; 2], resource: usize) -> Texture {
        Texture { sync, access, layout, resource: resource as *mut _, sub: [0; 6], flags: 0 }
    }

    #[test]
    fn narrow_to_compute_keeps_what_the_chain_does_not_cover() {
        let g = |b, a, ab| Global { sync: [b, a], access: [ab, ACCESS_COMMON] };
        let mut k = [g(SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS)];
        assert_eq!(narrow_to_compute(&mut k, 1), 1);
        assert_eq!(k[0].sync, [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]);
        let mut k = [g(SYNC_ALL, SYNC_ALL_SHADING, ACCESS_COMMON)];
        assert_eq!(narrow_to_compute(&mut k, 1), 0);
        assert_eq!(narrow_to_compute(&mut k, 2), 1);
        let mut k = [g(SYNC_ALL, SYNC_ALL, ACCESS_COPY_DEST), g(SYNC_COMPUTE_SHADING, SYNC_ALL, ACCESS_COMMON)];
        assert_eq!(narrow_to_compute(&mut k, 2), 0);
        let mut k = [g(SYNC_ALL_SHADING, SYNC_EXECUTE_INDIRECT, ACCESS_UNORDERED_ACCESS)];
        assert_eq!(narrow_to_compute(&mut k, 1), 0);
    }

    #[test]
    fn a_chain_starts_only_at_an_entry_broad_on_both_sides() {
        assert_eq!(entry_level([SYNC_ALL, SYNC_ALL]), 2);
        assert_eq!(entry_level([SYNC_ALL_SHADING, SYNC_ALL]), 1);
        assert_eq!(entry_level([SYNC_ALL, SYNC_COMPUTE_SHADING]), 0);
        assert_eq!(entry_level([SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING]), 0);
    }

    #[test]
    fn sync_after_narrows_shading_and_skips_indirect_and_all() {
        let mut k = [
            Global { sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] },
            Global { sync: [SYNC_COMPUTE_SHADING, SYNC_ALL], access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON] },
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            },
        ];
        let mut tx = [
            tex(
                [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
                0,
            ),
            tex(
                [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                [ACCESS_UNORDERED_ACCESS, 0x4],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET],
                0,
            ),
        ];
        let (n, deferred) = narrow_sync_after_for_dispatch(&mut k, &mut tx, true);
        assert_eq!(n, 2);
        assert_eq!(k[0].sync[1], SYNC_COMPUTE_SHADING);
        assert_eq!(tx[0].sync[1], SYNC_COMPUTE_SHADING);
        assert_eq!(tx[1].sync[1], SYNC_ALL_SHADING);
        assert_eq!(deferred, Some(ACCESS_SHADER_RESOURCE));
        assert_eq!(k[1].sync[1], SYNC_ALL);
        assert_eq!(k[2].sync[1], SYNC_EXECUTE_INDIRECT);
        let mut any = [Global { sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] }];
        assert_eq!(narrow_sync_after_for_dispatch(&mut any, &mut [], true), (1, None));
    }

    #[test]
    fn sync_after_narrows_only_after_computes_unordered_writes() {
        const SYNC_RENDER_TARGET: u32 = 0x40;
        const ACCESS_RENDER_TARGET: u32 = 0x8;
        let after = (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE);
        let g = |sync, access| Global { sync: [sync, after.0], access: [access, after.1] };
        let globals = [
            g(SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
            g(SYNC_COPY, ACCESS_COPY_DEST),
            g(SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS),
            g(SYNC_COMPUTE_SHADING, ACCESS_CONSTANT_BUFFER),
            g(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS),
        ];
        let t = |sync, access, layout| tex([sync, after.0], [access, after.1], [layout, LAYOUT_SHADER_RESOURCE], 0);
        let textures = [
            t(SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET),
            t(SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS),
            t(SYNC_COMPUTE_SHADING, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE),
            t(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS),
        ];
        let (mut k, mut tx) = (globals, textures);
        assert_eq!(narrow_sync_after_for_dispatch(&mut k, &mut tx, true), (2, Some(ACCESS_SHADER_RESOURCE)));
        for (now, was) in k[..4].iter().zip(&globals) {
            assert_eq!(now.sync, was.sync);
        }
        assert_eq!(k[4].sync, [SYNC_COMPUTE_SHADING; 2]);
        for (now, was) in tx[..3].iter().zip(&textures) {
            assert_eq!(now.sync, was.sync);
        }
        assert_eq!(tx[3].sync, [SYNC_COMPUTE_SHADING; 2]);
        let (mut k, mut tx) = (globals, textures);
        assert_eq!(narrow_sync_after_for_dispatch(&mut k, &mut tx, false).0, 9);
    }

    #[test]
    fn pending_barriers_merge_disjoint_and_split_on_the_same_texture() {
        let g = Global { sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [ACCESS_UNORDERED_ACCESS; 2] };
        let t = |r| {
            tex(
                [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
                r,
            )
        };
        let mut p = PendingBarriers::default();
        p.push(&[g], &[t(0x100)]);
        assert!(!p.conflicts_texture(&[t(0x200)]));
        p.push(&[g], &[t(0x200)]);
        assert_eq!((p.globals.len(), p.textures.len(), p.calls), (1, 2, 2));
        assert!(p.conflicts_texture(&[t(0x100)]));
    }

    #[test]
    fn texture_entries_narrow_from_compute_layouts_only() {
        let mut ts = [
            tex(
                [SYNC_ALL_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | 0x800],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
                0,
            ),
            tex(
                [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
                0,
            ),
            tex(
                [SYNC_ALL_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
                [ACCESS_COMMON, ACCESS_SHADER_RESOURCE | 0x800],
                [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
                0,
            ),
        ];
        assert_eq!(narrow_textures_to_compute(&mut ts, 1), 2);
        assert_eq!(ts[0].sync, [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY]);
        assert_eq!(ts[1].sync, [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING]);
        assert_eq!(ts[2].sync[0], SYNC_ALL_SHADING);
    }
}
