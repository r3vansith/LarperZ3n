//! `LARP_DEEP_BARRIERS` (on by default, `0` turns it off): three narrowings of the title's
//! barriers on top of Loom (`super::loom`):
//!
//! - Subsumption: a global entry Loom buffers that a wider buffered one
//!   covers in both syncs and both accesses is left out (and a buffered one
//!   the new one covers goes), where Loom kept every entry not identical
//!   ([`subsume`], [`push`]).
//! - Before a dispatch: a texture entry into GENERIC_READ whose SyncAfter
//!   names shading stages and the copy stage the host adds there (with
//!   COPY_SOURCE beside compute's accesses) gets SyncAfter COMPUTE_SHADING
//!   with the copy stage kept, its graphics read owed to the next work that
//!   is not a dispatch as Loom's own narrowing does
//!   ([`narrow_generic_read`]).
//! - A title call's texture entries ([`refine_textures`]): one from a
//!   read-only access to a read-only access in the same layout (no write, no
//!   discard) is left out; SyncBefore of one leaving a render target or a
//!   depth write that names all work or all shading is narrowed to the
//!   render target or depth stage.
//!
//! From the Atlas package's Loom C46 and C51A/C51B (GPL-3.0-or-later).

use super::{
    ACCESS_COMMON, ACCESS_COPY_SOURCE, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE, Global,
    LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET, LAYOUT_UNDEFINED, SYNC_ALL,
    SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_DEPTH_STENCIL, SYNC_DRAW, SYNC_INDEX_INPUT,
    SYNC_PIXEL_SHADING, SYNC_RAYTRACING, SYNC_RENDER_TARGET, SYNC_SPLIT, SYNC_VERTEX_SHADING, Texture,
};

const SYNC_NON_PIXEL_SHADING: u32 = 0x2000;
const ACCESS_RENDER_TARGET: u32 = 0x8;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
/// Accesses a texture is only read through.
const READ_ONLY: u32 = ACCESS_SHADER_RESOURCE | ACCESS_DEPTH_STENCIL_READ | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE;

const _: () = {
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(SYNC_DRAW == D3D12_BARRIER_SYNC_DRAW.0 as u32);
    assert!(SYNC_VERTEX_SHADING == D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32);
    assert!(SYNC_PIXEL_SHADING == D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32);
    assert!(SYNC_RENDER_TARGET == D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32);
    assert!(SYNC_NON_PIXEL_SHADING == D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32);
    assert!(SYNC_SPLIT == D3D12_BARRIER_SYNC_SPLIT.0 as u32);
    assert!(ACCESS_RENDER_TARGET == D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32);
    assert!(ACCESS_DEPTH_STENCIL_READ == D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32);
    assert!(ACCESS_RESOLVE_SOURCE == D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32);
};

/// Whether `LARP_DEEP_BARRIERS` is on (default on; `0`/`off`/`false` turns it off); logged once.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_DEEP_BARRIERS").ok().as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "off" | "false")
        );
        if on {
            tracing::info!(
                "LARP_DEEP_BARRIERS (on by default): Loom's buffered globals subsumed, GENERIC_READ textures narrowed before dispatches, read-to-read texture entries left out (Atlas Loom C46/C51A/C51B)"
            );
        }
        on
    })
}

/// `sync` with the stages its compound bits stand for.
fn expand(sync: u32) -> u32 {
    let mut s = sync;
    if s & SYNC_DRAW != 0 {
        s |= SYNC_INDEX_INPUT | SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_DEPTH_STENCIL | SYNC_RENDER_TARGET;
    }
    if s & SYNC_ALL_SHADING != 0 {
        s |= SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_NON_PIXEL_SHADING;
    }
    if s & SYNC_NON_PIXEL_SHADING != 0 {
        s |= SYNC_VERTEX_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    }
    s
}

fn sync_covers(big: u32, small: u32) -> bool {
    if (big | small) & SYNC_SPLIT != 0 {
        return big == small;
    }
    if big & SYNC_ALL != 0 {
        return true;
    }
    let small = expand(small);
    expand(big) & small == small
}

fn access_covers(big: u32, small: u32) -> bool {
    if big == ACCESS_NO_ACCESS || small == ACCESS_NO_ACCESS {
        return big == small;
    }
    big == ACCESS_COMMON || (small != ACCESS_COMMON && big & small == small)
}

/// Whether `big` covers every stage and access of `small`.
fn subsumes(big: &Global, small: &Global) -> bool {
    (0..2).all(|i| sync_covers(big.sync[i], small.sync[i]) && access_covers(big.access[i], small.access[i]))
}

/// `g` into `globals`: left out if one there covers it; those it covers go.
pub(super) fn push(globals: &mut Vec<Global>, g: Global) {
    if globals.iter().any(|p| subsumes(p, &g)) {
        return;
    }
    globals.retain(|p| !subsumes(&g, p));
    globals.push(g);
}

/// `globals` without the entries another of them covers.
pub(super) fn subsume(globals: &mut Vec<Global>) {
    if globals.len() > 1 {
        let all = std::mem::take(globals);
        for g in all {
            push(globals, g);
        }
    }
}

/// Before a dispatch, for a texture entry Loom's own narrowing leaves (it
/// names SYNC_COPY or COPY_SOURCE after): into GENERIC_READ, after shading
/// stages and the copy stage only, with compute's accesses and COPY_SOURCE:
/// SyncAfter COMPUTE_SHADING with the copy stage kept. The accesses owed to
/// graphics, if narrowed.
pub(super) fn narrow_generic_read(t: &mut Texture, shading: u32, has_compute: u32, compute: u32) -> Option<u32> {
    let after = t.sync[1];
    let narrows = t.layout[1] == LAYOUT_GENERIC_READ
        && after & has_compute != 0
        && after & !(shading | SYNC_COPY) == 0
        && after & shading & !SYNC_COMPUTE_SHADING != 0
        && t.access[1] != ACCESS_COMMON
        && t.access[1] & !(compute | ACCESS_COPY_SOURCE) == 0;
    if !narrows {
        return None;
    }
    t.sync[1] = SYNC_COMPUTE_SHADING | (after & SYNC_COPY);
    Some(t.access[1] & !ACCESS_COPY_SOURCE)
}

/// A title call's texture entries: read-to-read ones in one layout left out,
/// SyncBefore of a render target's or depth write's narrowed. How many.
pub(super) fn refine_textures(textures: &mut Vec<Texture>) -> u32 {
    let mut changed = 0;
    textures.retain_mut(|t| {
        if t.layout[0] == t.layout[1]
            && t.layout[0] != LAYOUT_UNDEFINED
            && t.flags == 0
            && t.access.iter().all(|&a| a != ACCESS_COMMON && a & !READ_ONLY == 0)
        {
            changed += 1;
            return false;
        }
        let wide = |own: u32| t.sync[0] != own && t.sync[0] & (SYNC_ALL | SYNC_ALL_SHADING | own) != 0;
        if t.layout[0] == LAYOUT_RENDER_TARGET && t.access[0] == ACCESS_RENDER_TARGET && wide(SYNC_RENDER_TARGET) {
            t.sync[0] = SYNC_RENDER_TARGET;
            changed += 1;
        } else if t.layout[0] == LAYOUT_DEPTH_STENCIL_WRITE
            && t.access[0] == ACCESS_DEPTH_STENCIL_WRITE
            && wide(SYNC_DEPTH_STENCIL)
        {
            t.sync[0] = SYNC_DEPTH_STENCIL;
            changed += 1;
        }
        true
    });
    changed
}

#[cfg(test)]
mod tests {
    use super::super::{ACCESS_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS};
    use super::*;

    fn tex(sync: [u32; 2], access: [u32; 2], layout: [u32; 2]) -> Texture {
        Texture { sync, access, layout, resource: std::ptr::null_mut(), sub: [0; 6], flags: 0 }
    }

    #[test]
    fn a_wider_global_covers_a_narrower_one_and_split_or_no_access_stay_exact() {
        let wide = Global { sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] };
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let mut g = vec![narrow];
        push(&mut g, wide);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].sync, wide.sync);
        push(&mut g, narrow);
        assert_eq!(g.len(), 1);
        let split = Global { sync: [SYNC_SPLIT, SYNC_COMPUTE_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] };
        push(&mut g, split);
        assert_eq!(g.len(), 2);
        let none = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS] };
        push(&mut g, none);
        assert_eq!(g.len(), 3);
    }

    #[test]
    fn generic_read_keeps_the_copy_stage_and_owes_the_shader_read() {
        let shading = 0x8 | 0x10 | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | 0x2000;
        let has_compute = SYNC_ALL | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | 0x2000;
        let compute = 0x2 | ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE;
        let mut t = tex(
            [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
        );
        assert_eq!(narrow_generic_read(&mut t, shading, has_compute, compute), Some(ACCESS_SHADER_RESOURCE));
        assert_eq!(t.sync[1], SYNC_COMPUTE_SHADING | SYNC_COPY);
        // Into another layout: left as it is.
        let mut u = tex(
            [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
            t.access,
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET],
        );
        assert_eq!(narrow_generic_read(&mut u, shading, has_compute, compute), None);
    }

    #[test]
    fn read_to_read_goes_and_target_and_depth_waits_narrow() {
        let mut list = vec![
            tex([SYNC_ALL_SHADING; 2], [ACCESS_SHADER_RESOURCE; 2], [LAYOUT_GENERIC_READ; 2]),
            tex([SYNC_ALL_SHADING; 2], [ACCESS_SHADER_RESOURCE; 2], [LAYOUT_SHADER_RESOURCE; 2]),
            tex(
                [SYNC_ALL_SHADING; 2],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
            ),
            tex(
                [SYNC_ALL, SYNC_ALL_SHADING],
                [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
                [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_GENERIC_READ],
            ),
            // A write in the same layout stays as it is.
            tex([SYNC_ALL_SHADING; 2], [ACCESS_UNORDERED_ACCESS; 2], [LAYOUT_UNORDERED_ACCESS; 2]),
        ];
        assert_eq!(refine_textures(&mut list), 4);
        assert_eq!(list.len(), 3);
        assert_eq!(list[0].sync[0], SYNC_RENDER_TARGET);
        assert_eq!(list[1].sync[0], SYNC_DEPTH_STENCIL);
        assert_eq!(list[2].sync, [SYNC_ALL_SHADING; 2]);
    }
}
