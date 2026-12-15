//! Refreshes of host copies that pass over title memory nothing was noted
//! written in (`LARP_COLD_SKIP=0` turns it off, `LARP_COLD_SKIP=alt`
//! alternates every 20 s for an A/B in one run; on by default).
//! Ported from `MrEikka/jaxe` (`shadow/cold_skip.rs`) with relative chunk
//! indexing and run-flush ordering fixes.
//!
//! A refresh walks every 64 KiB page of its range and compares the asking
//! the copy last took the page at with the asking that last found it
//! written ([`crate::shadow::Shadow`]'s `copy_stale`). A large copy that
//! many submissions refresh is walked whole each time, mostly to find
//! nothing.
//!
//! The journal keeps, per 2 MiB chunk ([`CHUNK_PAGES`] pages, aligned to
//! the address space), the number of its last write note (`crate::watch`).
//! A copy keeps per chunk (relative to its base chunk) that mark plus one,
//! taken when a walk of the whole chunk inside the copy left every page
//! fresh. While the mark is below it nothing was noted written in the chunk
//! since, so the chunk has no stale page and is passed over in O(1).

/// Pages of a chunk: 2 MiB of 64 KiB pages.
pub(crate) const CHUNK_PAGES: usize = 32;

/// `LARP_COLD_SKIP`: 0 off, 1 on (default), 2 alternating (`alt`).
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let val = std::env::var("LARP_COLD_SKIP").ok();
        let mode = parse_mode(val.as_deref());
        tracing::info!(
            "refreshes: {} (LARP_COLD_SKIP)",
            match mode {
                0 => "every page looked at",
                1 => "2 MiB chunks with no write since their last look passed over",
                _ => "passing over unwritten chunks alternates on and off every 20 s",
            }
        );
        mode
    })
}

fn parse_mode(val: Option<&str>) -> u8 {
    match val.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "false" | "off" | "no") => 0,
        Some("alt") => 2,
        _ => 1,
    }
}
