//! `LARP_ENTRY_CACHE` (on by default; `=0` turns it off): the entries a walk
//! of a table's list found from a record ([`super::State::list_entry`], the
//! bytes' place), kept by record and view kind in a small two-way cache on the
//! title list's state, so the same record in another slot or another table of
//! the same host list, live staging, heap and staging moves takes its word
//! again instead of a new walk.
//!
//! Ported from Atlas Loom C61 / dlih 1.4.1 (GPL-3.0-or-later).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Counts, Entry, Lasts, Own};

/// Sets of the cache (two ways each).
const SETS: usize = 256;
const SLOTS: usize = SETS * 2;

/// Entries walked, carried, taken from the cache, bytes' places, walked
/// anew ([`report`]).
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Whether `LARP_ENTRY_CACHE` is on (on by default; `0` or `off` disables); logged once.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on_by_default("LARP_ENTRY_CACHE");
        if on {
            tracing::info!("LARP_ENTRY_CACHE (on by default, =0 disables): table entries kept by record per host list (Atlas Loom C61)");
        }
        on
    })
}

#[derive(Clone, Copy, Default)]
struct Slot {
    record: [u64; 4],
    epoch: u32,
    word: u32,
    buffers: u64,
    textures: u64,
    objects: u64,
    kind: u8,
    own: u8,
    lasts: u8,
    /// Bit 0: the word names bytes by their place; bit 1: owed when made.
    flags: u8,
}

/// The cache of one title list's state.
#[derive(Default)]
pub(super) struct EntryCache {
    list_id: u64,
    live_serial: u64,
    heap_key: usize,
    moved: u64,
    epoch: u32,
    next_way: u8,
    slots: Option<Box<[Slot; SLOTS]>>,
}

impl EntryCache {
    fn set_of(record: [u64; 4], kind: u8) -> usize {
        let mut h = record[0]
            ^ record[1].rotate_left(13)
            ^ record[2].rotate_left(29)
            ^ record[3].rotate_left(47)
            ^ u64::from(kind).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        (h as usize) & (SETS - 1)
    }

    /// Everything cached goes.
    pub(super) fn invalidate(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            if let Some(slots) = self.slots.as_mut() {
                for s in slots.iter_mut() {
                    s.epoch = 0;
                }
            }
        }
        self.list_id = 0;
    }

    /// Before a walk: the cache holds for this host list, live serial, heap
    /// and moves only.
    pub(super) fn sync(&mut self, list_id: u64, live_serial: u64, heap_key: usize, moved: u64) {
        if self.epoch == 0
            || self.list_id != list_id
            || self.live_serial != live_serial
            || self.heap_key != heap_key
            || self.moved != moved
        {
            self.invalidate();
            (self.list_id, self.live_serial, self.heap_key, self.moved) = (list_id, live_serial, heap_key, moved);
        }
    }

    /// The entry cached for `record` of `kind`, and whether its word names
    /// bytes; none if not cached, or if `read` and its work is owed again at
    /// the counts `now`.
    pub(super) fn lookup(&self, record: [u64; 4], kind: u8, now: Counts, read: bool) -> Option<(Entry, bool)> {
        let slots = self.slots.as_deref()?;
        let base = Self::set_of(record, kind) * 2;
        let s = slots[base..base + 2].iter().find(|s| s.epoch == self.epoch && s.kind == kind && s.record == record)?;
        let lasts = match s.lasts {
            1 => Lasts::Opening,
            2 => Lasts::List,
            _ => Lasts::Counts,
        };
        let was_owed = s.flags & 2 != 0;
        let ready = match lasts {
            Lasts::List => true,
            Lasts::Counts => !was_owed && (s.buffers, s.textures) == (now.buffers, now.textures),
            Lasts::Opening => !was_owed && s.objects == now.objects,
        };
        if !ready && read {
            return None;
        }
        let own = match s.own {
            1 => Own::View,
            2 => Own::Refused,
            3 => Own::Place,
            _ => Own::None,
        };
        Some((Entry { word: s.word, owed: !ready, lasts, own }, s.flags & 1 != 0))
    }

    /// Whether an entry walked may be cached ([`Own::None`], or
    /// [`Own::Place`] of bytes or of constants read in place).
    pub(super) fn may_keep(entry: &Entry, bytes: bool) -> bool {
        match entry.own {
            Own::None => true,
            Own::Place => bytes || entry.word & larp_shader::emit::CONSTANTS_IN_HEAP != 0,
            Own::View | Own::Refused => false,
        }
    }

    /// `entry`, walked from `record` of `kind` at the counts `now`, kept.
    pub(super) fn insert(&mut self, record: [u64; 4], kind: u8, entry: &Entry, bytes: bool, now: Counts) {
        let epoch = self.epoch;
        let slots = self.slots.get_or_insert_with(|| Box::new([Slot::default(); SLOTS]));
        let base = Self::set_of(record, kind) * 2;
        let same = |s: &Slot| s.epoch == epoch && s.kind == kind && s.record == record;
        let way = if same(&slots[base]) {
            0
        } else if same(&slots[base + 1]) {
            1
        } else if slots[base].epoch != epoch {
            0
        } else if slots[base + 1].epoch != epoch {
            1
        } else {
            self.next_way ^= 1;
            usize::from(self.next_way)
        };
        slots[base + way] = Slot {
            record,
            epoch,
            word: entry.word,
            buffers: now.buffers,
            textures: now.textures,
            objects: now.objects,
            kind,
            own: entry.own as u8,
            lasts: entry.lasts as u8,
            flags: u8::from(bytes) | (u8::from(entry.owed) << 1),
        };
    }
}

/// One walk's counts: entries, carried, from the cache, bytes, walked anew.
pub(super) fn counted(each: [u64; 5]) {
    if each[0] != 0 {
        for (s, n) in STATS.iter().zip(each) {
            s.fetch_add(n, Relaxed);
        }
    }
}

/// Called once a second with that second's `frames`: every 30 s, with the
/// switch on, an INFO line with the entries per frame.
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
    let [walked, carried, cached, bytes, anew] = STATS.each_ref().map(|s| s.swap(0, Relaxed) as f64 / f);
    tracing::info!(
        "LARP_ENTRY_CACHE per frame over the last 30 s: entries {walked:.0}, carried {carried:.0}, from the cache {cached:.0}, bytes' places {bytes:.0}, walked anew {anew:.0}"
    );
    *span = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hit_a_kind_miss_owed_counts_and_a_context_change() {
        let mut cache = EntryCache::default();
        let now = Counts { moved: 1, buffers: 10, textures: 20, objects: 30 };
        cache.sync(100, 1, 0x1000, now.moved);
        let rec = [0x1111, 0x2222, 0x3333, 0x4444];
        let entry = Entry { word: 42, owed: false, lasts: Lasts::Counts, own: Own::None };
        cache.insert(rec, 0, &entry, false, now);
        let (hit, bytes) = cache.lookup(rec, 0, now, true).expect("hit");
        assert_eq!(hit.word, 42);
        assert!(!hit.owed && !bytes);
        assert!(cache.lookup(rec, 1, now, true).is_none());
        let emptied = Counts { buffers: 11, ..now };
        assert!(cache.lookup(rec, 0, emptied, true).is_none());
        assert!(cache.lookup(rec, 0, emptied, false).expect("unread hit").0.owed);
        cache.sync(100, 1, 0x1000, 2);
        assert!(cache.lookup(rec, 0, now, false).is_none());
    }

    #[test]
    fn only_what_a_walk_finds_again_is_kept() {
        let e = |own| Entry { word: 0, owed: false, lasts: Lasts::List, own };
        assert!(EntryCache::may_keep(&e(Own::None), false));
        assert!(EntryCache::may_keep(&e(Own::Place), true));
        assert!(!EntryCache::may_keep(&e(Own::Place), false));
        assert!(!EntryCache::may_keep(&e(Own::View), false));
        assert!(!EntryCache::may_keep(&e(Own::Refused), false));
    }
}
