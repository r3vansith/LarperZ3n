//! `LARP_UPLOAD_POOL` (on by default; `=0` turns it off): mapped upload
//! buffers of 64 KiB to 32 MiB are kept when let go and given to the next ask
//! of the same power-of-two size class, instead of creating and freeing a
//! D3D12 upload buffer for every list upload, texture-event arena, pieces
//! arena, buffer of its own and mip upload.
//!
//! Ported from Atlas v1.9 C54/C60 / dlih 1.4.1 (GPL-3.0-or-later).
//!
//! At most 256 MiB are kept (16 per class); above 128 MiB, buffers unused for
//! 600 frames are released (checked once a second).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::hostmem::Pool;

/// The smallest and largest size class.
const MIN: u64 = 64 << 10;
const MAX: u64 = 32 << 20;
/// Classes, 64 KiB to 32 MiB.
const CLASSES: usize = 10;
/// Maximum bytes retained in pool.
const CAP: u64 = 256 << 20;
/// Soft bound: above this, buffers unused for [`IDLE_FRAMES`] are trimmed.
const SOFT: u64 = 128 << 20;
/// Maximum buffers kept per class.
const PER_CLASS: usize = 16;
const IDLE_FRAMES: u64 = 600;

/// Whether `LARP_UPLOAD_POOL` is on (on by default; `0` or `off` disables); logged once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on_from(std::env::var_os("LARP_UPLOAD_POOL").as_deref());
        if on {
            tracing::info!(
                "LARP_UPLOAD_POOL (on by default, =0 disables): upload buffers of 64 KiB to 32 MiB pooled for reuse \
                 (cap 256 MiB, soft trim >128 MiB; Atlas v1.9 C54/C60)"
            );
        }
        on
    })
}

fn on_from(value: Option<&std::ffi::OsStr>) -> bool {
    larp_core::switch::value_on_by_default("LARP_UPLOAD_POOL", value)
}

/// Power-of-two size class index and byte count for `size`.
fn class(size: u64) -> Option<(usize, u64)> {
    if size == 0 || size > MAX {
        return None;
    }
    let bytes = size.max(MIN).next_power_of_two();
    let index = (bytes.trailing_zeros() - MIN.trailing_zeros()) as usize;
    (index < CLASSES).then_some((index, bytes))
}

struct Entry<T> {
    item: T,
    bytes: u64,
    frame: u64,
}

struct Shelves<T> {
    classes: [Mutex<Vec<Entry<T>>>; CLASSES],
    bytes: AtomicU64,
}

impl<T> Shelves<T> {
    const fn new() -> Self {
        Shelves {
            classes: [const { Mutex::new(Vec::new()) }; CLASSES],
            bytes: AtomicU64::new(0),
        }
    }

    fn take(&self, size: u64) -> Option<(T, u64)> {
        let (index, _) = class(size)?;
        let entry = self.classes[index]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()?;
        self.bytes.fetch_sub(entry.bytes, Relaxed);
        Some((entry.item, entry.bytes))
    }

    fn give(&self, item: T, bytes: u64, frame: u64) -> Result<(), T> {
        let Some((index, class_bytes)) = class(bytes) else {
            return Err(item);
        };
        if class_bytes != bytes || self.bytes.load(Relaxed).saturating_add(bytes) > CAP {
            return Err(item);
        }
        let mut shelf = self.classes[index]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if shelf.len() >= PER_CLASS {
            return Err(item);
        }
        if self.bytes.fetch_add(bytes, Relaxed).saturating_add(bytes) > CAP {
            self.bytes.fetch_sub(bytes, Relaxed);
            return Err(item);
        }
        shelf.push(Entry { item, bytes, frame });
        Ok(())
    }

    fn trim(&self, now: u64) -> Vec<T> {
        let mut out = Vec::new();
        for shelf in self.classes.iter().rev() {
            if self.bytes.load(Relaxed) <= SOFT {
                break;
            }
            let mut shelf = shelf.lock().unwrap_or_else(|e| e.into_inner());
            let mut i = 0;
            while i < shelf.len() && self.bytes.load(Relaxed) > SOFT {
                if now.saturating_sub(shelf[i].frame) >= IDLE_FRAMES {
                    let entry = shelf.swap_remove(i);
                    self.bytes.fetch_sub(entry.bytes, Relaxed);
                    out.push(entry.item);
                } else {
                    i += 1;
                }
            }
        }
        out
    }

    #[cfg(test)]
    fn drain(&self) -> Vec<T> {
        let mut out = Vec::new();
        for shelf in &self.classes {
            let mut shelf = shelf.lock().unwrap_or_else(|e| e.into_inner());
            for entry in shelf.drain(..) {
                self.bytes.fetch_sub(entry.bytes, Relaxed);
                out.push(entry.item);
            }
        }
        out
    }
}

struct Kept {
    buffer: ID3D12Resource,
    data: usize,
}
// SAFETY: D3D12 resources are free-threaded; the mapping lives as long as
// the buffer and is written only by whoever took it.
unsafe impl Send for Kept {}

static SHELVES: Shelves<Kept> = Shelves::new();
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const HITS: usize = 0;
const MADE: usize = 1;
const BACK: usize = 2;
const TRIMMED: usize = 3;

pub(crate) fn take(host: &super::Host, size: u64) -> Option<(ID3D12Resource, *mut u8, u64, bool)> {
    if on()
        && let Some((_, bytes)) = class(size)
    {
        if let Some((kept, bytes)) = SHELVES.take(size) {
            COUNTS[HITS].fetch_add(1, Relaxed);
            return Some((kept.buffer, kept.data as *mut u8, bytes, true));
        }
        COUNTS[MADE].fetch_add(1, Relaxed);
        let (buffer, data) = host.upload_buffer(Pool::Upload, bytes)?;
        return Some((buffer, data, bytes, true));
    }
    let (buffer, data) = host.upload_buffer(Pool::Upload, size)?;
    Some((buffer, data, size, false))
}

pub(crate) fn give_back(buffer: ID3D12Resource, data: *mut u8, bytes: u64) {
    if !on() || data.is_null() {
        return;
    }
    let kept = Kept {
        buffer,
        data: data as usize,
    };
    if SHELVES.give(kept, bytes, crate::frame::current()).is_ok() {
        COUNTS[BACK].fetch_add(1, Relaxed);
    }
}

/// Called once a second from the host frame meter: trims idle buffers above
/// 128 MiB and logs a 60-second summary.
pub(crate) fn second() {
    if !on() {
        return;
    }
    let gone = SHELVES.trim(crate::frame::current());
    COUNTS[TRIMMED].fetch_add(gone.len() as u64, Relaxed);
    drop(gone);
    static SECONDS: AtomicU64 = AtomicU64::new(0);
    if SECONDS.fetch_add(1, Relaxed) % 60 != 59 {
        return;
    }
    let [hits, made, back, trimmed] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    tracing::info!(
        "LARP_UPLOAD_POOL last 60 s: {hits} reused, {made} created, {back} returned, {trimmed} trimmed; {:.0} MB kept",
        SHELVES.bytes.load(Relaxed) as f64 / f64::from(1 << 20)
    );
}

/// Shared upload buffer returned to the pool when its last `Arc` drops.
pub(crate) struct PooledUpload {
    buffer: Option<ID3D12Resource>,
    data: usize,
    bytes: u64,
    pooled: bool,
    not_back: AtomicBool,
}
// SAFETY: D3D12 resources are free-threaded; `data` is the buffer's mapping
// for its life, written only by whoever cut the bytes.
unsafe impl Send for PooledUpload {}
unsafe impl Sync for PooledUpload {}

impl PooledUpload {
    pub(crate) fn take(host: &super::Host, size: u64, debug_name: &str) -> Option<Arc<Self>> {
        let (buffer, data, bytes, pooled) = take(host, size)?;
        if !debug_name.is_empty() {
            super::name(&buffer, || debug_name.to_owned());
        }
        Some(Arc::new(Self {
            buffer: Some(buffer),
            data: data as usize,
            bytes,
            pooled,
            not_back: AtomicBool::new(false),
        }))
    }

    pub(crate) fn resource(&self) -> &ID3D12Resource {
        self.buffer
            .as_ref()
            .expect("a pooled upload's buffer lives until its drop")
    }

    pub(crate) fn data(&self) -> *mut u8 {
        self.data as *mut u8
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn let_go_at_drop(&self) {
        self.not_back.store(true, Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn unpooled(buffer: ID3D12Resource) -> Arc<Self> {
        Arc::new(Self {
            buffer: Some(buffer),
            data: 0,
            bytes: 0,
            pooled: false,
            not_back: AtomicBool::new(true),
        })
    }
}

impl Drop for PooledUpload {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take()
            && self.pooled
            && !self.not_back.load(Relaxed)
        {
            give_back(buffer, self.data as *mut u8, self.bytes);
        }
    }
}

/// Deduplicates `uploads` by `Arc` pointer for single retirement.
pub(crate) fn once_each(
    uploads: impl IntoIterator<Item = Arc<PooledUpload>>,
) -> Vec<Arc<PooledUpload>> {
    let mut out: Vec<Arc<PooledUpload>> = Vec::new();
    for u in uploads {
        if !out.iter().any(|e| Arc::ptr_eq(e, &u)) {
            out.push(u);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{CAP, IDLE_FRAMES, MAX, MIN, PER_CLASS, SOFT, Shelves, class, on_from};

    #[test]
    fn on_by_default_and_zero_turns_it_off() {
        use std::ffi::OsStr;
        assert!(on_from(None));
        assert!(on_from(Some(OsStr::new("1"))));
        assert!(!on_from(Some(OsStr::new("0"))));
        assert!(!on_from(Some(OsStr::new("off"))));
    }

    #[test]
    fn sizes_go_to_power_of_two_classes_from_64_kib_to_32_mib() {
        assert_eq!(class(0), None);
        assert_eq!(class(1), Some((0, MIN)));
        assert_eq!(class(MIN), Some((0, MIN)));
        assert_eq!(class(MIN + 1), Some((1, 2 * MIN)));
        assert_eq!(class(3 << 20), Some((6, 4 << 20)));
        assert_eq!(class(MAX), Some((9, MAX)));
        assert_eq!(class(MAX + 1), None);
    }

    #[test]
    fn drain_lets_go_of_everything_kept() {
        let s: Shelves<u32> = Shelves::new();
        assert!(s.give(1, MIN, 0).is_ok());
        assert!(s.give(2, MAX, 0).is_ok());
        let mut gone = s.drain();
        gone.sort_unstable();
        assert_eq!(gone, [1, 2]);
        assert_eq!(s.bytes.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert!(s.take(MIN).is_none());
    }

    #[test]
    fn a_buffer_given_back_is_taken_by_the_next_ask_of_its_class() {
        let s: Shelves<u32> = Shelves::new();
        assert!(s.take(100).is_none());
        assert!(s.give(7, 1 << 20, 0).is_ok());
        assert_eq!(s.take(300 << 10), None);
        assert_eq!(s.take((1 << 20) - 5), Some((7, 1 << 20)));
        assert!(s.take(1 << 20).is_none());
        assert_eq!(s.bytes.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert_eq!(s.give(8, 3 << 20, 0), Err(8));
        assert_eq!(s.give(9, MAX * 2, 0), Err(9));
    }

    #[test]
    fn the_pool_keeps_at_most_256_mib_and_16_a_class() {
        let s: Shelves<u32> = Shelves::new();
        for i in 0..PER_CLASS as u32 {
            assert!(s.give(i, MIN, 0).is_ok());
        }
        assert_eq!(s.give(99, MIN, 0), Err(99));
        let s: Shelves<u32> = Shelves::new();
        let mut kept = 0;
        for i in 0..20 {
            if s.give(i, MAX, 0).is_ok() {
                kept += 1;
            }
        }
        assert_eq!(kept as u64, CAP / MAX);
    }

    #[test]
    fn idle_buffers_go_only_above_128_mib_and_down_to_it() {
        let s: Shelves<u32> = Shelves::new();
        for i in 0..4 {
            assert!(s.give(i, MAX, 0).is_ok());
        }
        assert!(s.trim(10_000).is_empty());
        for i in 4..8 {
            assert!(s.give(i, MAX, 100).is_ok());
        }
        assert_eq!(s.trim(100 + IDLE_FRAMES - 1).len(), 4);
        assert_eq!(s.bytes.load(std::sync::atomic::Ordering::Relaxed), SOFT);
        assert!(s.trim(100_000).is_empty());
    }
}
