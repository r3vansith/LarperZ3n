//! PR #248's (sov87) DLSS Ray Reconstruction fixes, each off until verified here (owner,
//! 2026-12-08). `LARP_RR_FIXES`: a comma list of
//! - `reset`: the G-buffers seen are forgotten and a ray reconstruction failure forgiven at the
//!   title's frame reset and when it makes its upscaler context again; the G-buffer is no longer
//!   watched once the context is destroyed;
//! - `fallback`: a G-buffer target with no host copy (one let go across a frame reset) sends that
//!   frame to Super Resolution instead of ray reconstruction's end for the run;
//! - `exposure`: a kept DLSS feature serves only a dispatch asking for the same auto exposure
//!   (before: one made with auto exposure also served one that brings its exposure);
//!
//! or `all`. PR #248's other two (a smaller G-buffer not taking the larger one's place, the guide
//! outputs grown to the largest render size) are not here: the first is #214's G-buffers by size
//! (`crate::gbuffer`), the second would give the held guides of `crate::rrhold` another size.

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fix {
    Reset = 1,
    Fallback = 2,
    Exposure = 4,
}

fn parse(text: &str) -> u8 {
    text.split([',', ' ', ';'])
        .map(|w| w.trim().to_ascii_lowercase())
        .fold(0, |bits, w| {
            bits | match w.as_str() {
                "all" | "1" | "on" => 7,
                "reset" => Fix::Reset as u8,
                "fallback" => Fix::Fallback as u8,
                "exposure" => Fix::Exposure as u8,
                _ => 0,
            }
        })
}

fn bits() -> u8 {
    static BITS: OnceLock<u8> = OnceLock::new();
    *BITS.get_or_init(|| {
        let bits = std::env::var("LARP_RR_FIXES").map_or(0, |t| parse(&t));
        if bits != 0 {
            let names: Vec<_> = [(Fix::Reset, "reset"), (Fix::Fallback, "fallback"), (Fix::Exposure, "exposure")]
                .into_iter()
                .filter(|(f, _)| bits & *f as u8 != 0)
                .map(|(_, n)| n)
                .collect();
            tracing::info!("DLSS Ray Reconstruction: PR #248's fixes on: {} (LARP_RR_FIXES)", names.join(", "));
        }
        bits
    })
}

/// Whether `fix` is asked (`LARP_RR_FIXES`).
pub(crate) fn on(fix: Fix) -> bool {
    bits() & fix as u8 != 0
}

/// Whether a kept feature made with `made` auto exposure serves a dispatch asking for `asked`.
pub(crate) fn exposure_fits(made: bool, asked: bool, exact: bool) -> bool {
    if exact { made == asked } else { made || !asked }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_read() {
        assert_eq!(parse(""), 0);
        assert_eq!(parse("0"), 0);
        assert_eq!(parse("all"), 7);
        assert_eq!(parse("reset"), 1);
        assert_eq!(parse("reset, exposure"), 5);
        assert_eq!(parse("Fallback"), 2);
        assert_eq!(parse("nonsense"), 0);
    }

    #[test]
    fn exposure_as_before_unless_exact() {
        // As before: a feature with auto exposure serves both.
        assert!(exposure_fits(true, false, false));
        assert!(exposure_fits(true, true, false));
        assert!(!exposure_fits(false, true, false));
        // `exposure`: only the same.
        assert!(!exposure_fits(true, false, true));
        assert!(exposure_fits(false, false, true));
        assert!(exposure_fits(true, true, true));
    }
}
