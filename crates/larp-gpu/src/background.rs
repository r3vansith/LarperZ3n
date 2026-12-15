//! `LARP_D3D12_BACKGROUND` (off by default; `=1` leaves the runtime's
//! background work as it is): switches off the D3D12 runtime's background
//! shader recompilation ("D3D Background Thread"s) via
//! `ID3D12Device6::SetBackgroundProcessingMode`.
//!
//! Ported from dlih / dsvk/bandaid (GPL-3.0-or-later), after Darner's
//! `DARNER_D3D12_BACKGROUND`. Requires Windows Developer Mode
//! (`AllowDevelopmentWithoutDevLicense = 1`); otherwise the runtime refuses
//! the call and a warning is logged.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK, D3D12_MEASUREMENTS_ACTION_KEEP_ALL, ID3D12Device,
    ID3D12Device6,
};
use windows::core::Interface;

/// Where Windows keeps the Developer Mode setting (HKEY_LOCAL_MACHINE).
pub const DEV_MODE_KEY: &str = r"SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock";
/// The DWORD that is 1 with Developer Mode on.
pub const DEV_MODE_VALUE: &str = "AllowDevelopmentWithoutDevLicense";

/// What the call came to: the background work switched off, or why not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// Switched off.
    Off,
    /// Left on by `LARP_D3D12_BACKGROUND=1`.
    LeftOn,
    /// The device has no `ID3D12Device6`.
    NoDevice6,
    /// The runtime refused the call (Windows Developer Mode off, as a rule).
    Refused,
}

impl Outcome {
    /// Whether the driver's background threads still run because the call
    /// could not switch them off (not because a switch asked for them).
    #[cfg(test)]
    pub(crate) fn still_running_unasked(self) -> bool {
        matches!(self, Outcome::NoDevice6 | Outcome::Refused)
    }
}

/// Called once the host device is made.
pub(crate) fn at_device(device: &ID3D12Device) -> Outcome {
    if larp_core::switch::on("LARP_D3D12_BACKGROUND") {
        tracing::info!("the runtime's background shader work is left as it is (LARP_D3D12_BACKGROUND=1)");
        return Outcome::LeftOn;
    }
    let Ok(device6) = device.cast::<ID3D12Device6>() else {
        tracing::warn!("LARP_D3D12_BACKGROUND: the device has no ID3D12Device6; background work left as it is");
        return Outcome::NoDevice6;
    };
    // SAFETY: a plain device setting; no event or out value.
    let set = unsafe {
        device6.SetBackgroundProcessingMode(
            D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
            D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
            None,
            None,
        )
    };
    match set {
        Ok(()) => {
            tracing::info!(
                ok = true,
                "the runtime's background shader work is switched off, off by default (LARP_D3D12_BACKGROUND=1 turns it back on)"
            );
            Outcome::Off
        }
        Err(e) => {
            let dev = developer_mode();
            tracing::warn!(
                ok = false,
                error = %e,
                windows_developer_mode = developer_mode_word(dev),
                "{}",
                refused_text(dev)
            );
            Outcome::Refused
        }
    }
}

fn refused_text(dev: Option<bool>) -> &'static str {
    match dev {
        Some(true) => {
            "the runtime's background shader work could NOT be switched off, though Windows Developer Mode is on: \
             the graphics driver may keep compiling shaders on its D3D Background threads beside the game"
        }
        _ => {
            "the runtime's background shader work could NOT be switched off: SetBackgroundProcessingMode needs Windows \
             Developer Mode (Settings > System > For developers), which is off on this PC"
        }
    }
}

fn developer_mode_word(dev: Option<bool>) -> &'static str {
    match dev {
        Some(true) => "on",
        Some(false) => "off",
        None => "unknown (the registry value could not be read)",
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Windows Developer Mode as the registry has it: `Some(false)` when the
/// value is missing or 0, `None` when the key could not be read for another
/// reason.
pub fn developer_mode() -> Option<bool> {
    use windows_sys::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RegGetValueW};
    let (key, name) = (wide(DEV_MODE_KEY), wide(DEV_MODE_VALUE));
    let mut value = 0u32;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: NUL-terminated names and a DWORD-sized out value.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&raw mut value).cast(),
            &mut size,
        )
    };
    match status {
        ERROR_SUCCESS => Some(value != 0),
        ERROR_FILE_NOT_FOUND => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_refused_or_missing_call_leaves_the_threads_unasked() {
        assert!(Outcome::Refused.still_running_unasked());
        assert!(Outcome::NoDevice6.still_running_unasked());
        assert!(!Outcome::Off.still_running_unasked());
        assert!(!Outcome::LeftOn.still_running_unasked(), "LARP_D3D12_BACKGROUND=1 asked for them");
    }

    #[test]
    fn the_warning_names_developer_mode() {
        let off = refused_text(Some(false));
        assert!(off.contains("Windows Developer Mode"));
        assert!(off.contains("For developers"));
        assert_eq!(refused_text(None), off, "unknown reads as off");
        assert!(refused_text(Some(true)).contains("though Windows Developer Mode is on"));
    }

    #[test]
    fn this_pc_answers() {
        assert!(developer_mode().is_some());
    }
}
