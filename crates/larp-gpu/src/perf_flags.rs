//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

/// `LARP_UPLOAD_ON_DIRECT=1`: opt-in routing of host buffer/piece uploads onto
/// the `GRAPHICS` (DIRECT) queue instead of the separate SDMA `copy_queue`
/// (OFF by default, matching `MrEikka/jaxe`'s `JAXE_COPY_ON_GRAPHICS`).
#[inline]
pub(crate) fn upload_on_direct() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_UPLOAD_ON_DIRECT").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        });
        tracing::info!(
            on,
            "perf: host buffer/piece uploads on GRAPHICS queue (LARP_UPLOAD_ON_DIRECT)"
        );
        on
    })
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// Whether to install the title's native fence wait detour on supported builds.
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_FENCE_WAIT", "title fence wait")
}

/// `LARP_OPT_RECORD_PRIORITY` (default ON = 1 on Windows for 6c/12t Zen 3;
/// set `0`/`off` to disable or `ab` to alternate per frame-rate log line):
/// raises the title's list-recording threads to `THREAD_PRIORITY_HIGHEST`
/// (`larpcity/larp#6004`, measured -6.1 ms/frame on 6-core Ryzen).
pub(crate) fn opt_record_priority() -> u8 {
    #[cfg(windows)]
    {
        *RECORD_PRIORITY.get_or_init(|| {
            let mode = record_priority_mode(std::env::var_os("LARP_OPT_RECORD_PRIORITY").as_deref());
            tracing::info!(mode, "perf: title recording threads at HIGHEST priority (LARP_OPT_RECORD_PRIORITY)");
            mode
        })
    }
    #[cfg(not(windows))]
    {
        0
    }
}

#[cfg(windows)]
static RECORD_PRIORITY: OnceLock<u8> = OnceLock::new();

pub(crate) fn record_priority_if_read() -> u8 {
    #[cfg(windows)]
    {
        RECORD_PRIORITY.get().copied().unwrap_or(0)
    }
    #[cfg(not(windows))]
    {
        0
    }
}

#[cfg(any(windows, test))]
fn record_priority_mode(value: Option<&std::ffi::OsStr>) -> u8 {
    match value.and_then(|v| v.to_str()).map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => 0,
        Some(v) if v.eq_ignore_ascii_case("ab") => 2,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::flag_on;
    use std::ffi::OsStr;

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }
}
