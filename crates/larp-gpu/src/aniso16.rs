//! `LARP_ANISO_16=1` (off by default; larpcity/larp #2910 by Jordanmuss99,
//! GPL-3.0-or-later): every anisotropic sampler filters at 16x, the
//! console's samplers (`crate::sampler::console`) and the shaders' static
//! ones (`crate::pipeline::host`) alike. The title asks 2x to 8x; under an
//! upscaler's lower render resolution that blurs roads, wood and shores
//! seen at a slant. Point and bilinear samplers are left as they are.
//!
//! Read once for the run, so that the static samplers made first in a fixed
//! order on NVIDIA (`crate::pipeline::samplers::prime`), the root signatures
//! and the console's samplers all agree. On, the promoted forms of the
//! title's anisotropic static samplers get places of their own after the
//! title's (`TITLE_ANISO16`): their pipelines' blobs are named apart from
//! the 2x to 8x ones and are compiled once, on the first run with it on.
//! Off, nothing changes: the same samplers, places and blob names.

use std::borrow::Cow;
use std::sync::OnceLock;

use larp_shader::emit::StaticSampler;

/// `LARP_ANISO_16=1`, read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_ANISO_16");
        if on {
            tracing::info!("samplers: anisotropic ones filter at 16x (LARP_ANISO_16=1)");
        }
        on
    })
}

/// Whether a host filter code is anisotropic (plain, comparison, minimum or
/// maximum reduction; point or linear mip).
pub(crate) fn anisotropic(filter: u32) -> bool {
    filter & !0x181 == 0x54
}

/// `s` with 16x anisotropy if it is anisotropic; else as it is.
pub(crate) fn promote(s: &StaticSampler) -> StaticSampler {
    let mut out = *s;
    if anisotropic(out.filter) {
        out.max_anisotropy = 16;
    }
    out
}

/// A shader's static samplers as its root signature takes them: promoted
/// with `LARP_ANISO_16=1`, else the same ones (borrowed).
pub(crate) fn static_samplers(samplers: &[StaticSampler]) -> Cow<'_, [StaticSampler]> {
    if on() && samplers.iter().any(|s| anisotropic(s.filter)) {
        Cow::Owned(samplers.iter().map(promote).collect())
    } else {
        Cow::Borrowed(samplers)
    }
}

/// A console sampler's host anisotropy (`anisotropy`, clamped to 1..=16):
/// 16 with `LARP_ANISO_16=1`.
pub(crate) fn console(anisotropy: u32) -> u32 {
    if on() { 16 } else { anisotropy.clamp(1, 16) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(filter: u32, max_anisotropy: u32) -> StaticSampler {
        StaticSampler {
            filter,
            address: [1, 1, 1],
            mip_lod_bias: 0.0,
            max_anisotropy,
            comparison: 1,
            border: 0,
            min_lod: 0.0,
            max_lod: 12.0,
        }
    }

    #[test]
    fn only_anisotropic_filters_are_promoted() {
        for f in [0x55, 0x54, 0xd5, 0x155, 0x1d5] {
            assert!(anisotropic(f), "{f:#x}");
            assert_eq!(promote(&sampler(f, 4)).max_anisotropy, 16);
        }
        for f in [0x0, 0x14, 0x15, 0x95, 0x1, 0x10] {
            assert!(!anisotropic(f), "{f:#x}");
            assert_eq!(promote(&sampler(f, 1)), sampler(f, 1));
        }
    }
}
