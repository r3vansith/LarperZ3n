//! `LARP_RECORD_PACK` (on by default; `=0` turns it off): the vertex and index
//! buffer views last set on a host list are kept on [`super::State`], and a
//! draw whose views are the same as those does not set them again
//! (`IASetVertexBuffers`, `IASetIndexBuffer`). Its other part is the staged
//! views' read-lock fast path (`descriptor/stage.rs`).
//!
//! Ported from Atlas C48 / dlih 1.4.1 (GPL-3.0-or-later).

use windows::Win32::Graphics::Direct3D12::{D3D12_INDEX_BUFFER_VIEW, D3D12_VERTEX_BUFFER_VIEW};

/// Whether `LARP_RECORD_PACK` is on (on by default; `0` or `off` disables); logged once.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on_by_default("LARP_RECORD_PACK");
        if on {
            tracing::info!(
                "LARP_RECORD_PACK (on by default, =0 disables): redundant IA buffer views skipped and staged views read under shared lock (Atlas C48)"
            );
        }
        on
    })
}

/// The views last set on the host list `list` (0: none known).
#[derive(Default)]
pub(crate) struct IaCache {
    list: u64,
    vertex: Vec<D3D12_VERTEX_BUFFER_VIEW>,
    index: Option<D3D12_INDEX_BUFFER_VIEW>,
}

fn same_vertex(a: &D3D12_VERTEX_BUFFER_VIEW, b: &D3D12_VERTEX_BUFFER_VIEW) -> bool {
    a.BufferLocation == b.BufferLocation && a.SizeInBytes == b.SizeInBytes && a.StrideInBytes == b.StrideInBytes
}

impl IaCache {
    /// Nothing known: the next views are set.
    pub(crate) fn forget(&mut self) {
        self.list = 0;
        self.vertex.clear();
        self.index = None;
    }

    fn on_list(&mut self, list: u64) {
        if self.list != list {
            self.forget();
            self.list = list;
        }
    }

    /// Whether `views` are to be set on `list` (noted as set when they are).
    pub(crate) fn vertex(&mut self, list: u64, views: &[D3D12_VERTEX_BUFFER_VIEW]) -> bool {
        self.on_list(list);
        if self.vertex.len() == views.len() && self.vertex.iter().zip(views).all(|(a, b)| same_vertex(a, b)) {
            return false;
        }
        self.vertex.clear();
        self.vertex.extend_from_slice(views);
        true
    }

    /// Whether `view` is to be set on `list` (noted as set when it is).
    pub(crate) fn index(&mut self, list: u64, view: &D3D12_INDEX_BUFFER_VIEW) -> bool {
        self.on_list(list);
        if self.index.is_some_and(|c| {
            c.BufferLocation == view.BufferLocation && c.SizeInBytes == view.SizeInBytes && c.Format == view.Format
        }) {
            return false;
        }
        self.index = Some(*view);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_views_on_the_same_list_are_set_once() {
        let v = |at: u64| D3D12_VERTEX_BUFFER_VIEW { BufferLocation: at, SizeInBytes: 64, StrideInBytes: 16 };
        let mut c = IaCache::default();
        assert!(c.vertex(1, &[v(10), v(20)]));
        assert!(!c.vertex(1, &[v(10), v(20)]));
        assert!(c.vertex(1, &[v(10)]));
        assert!(c.vertex(2, &[v(10)]));
        c.forget();
        assert!(c.vertex(2, &[v(10)]));
        let i = D3D12_INDEX_BUFFER_VIEW { BufferLocation: 5, SizeInBytes: 8, ..Default::default() };
        assert!(c.index(2, &i));
        assert!(!c.index(2, &i));
        assert!(c.index(3, &i));
    }
}
