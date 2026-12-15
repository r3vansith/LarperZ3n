//! RET-B: a direct, narrowly bounded alternative draw for AMD RDNA 4 weapon reticles
//! (credit: Guru#3934), consulted only after the normal mesh path declined.
//! Neither guest roots nor pipeline slots are changed here. All fallible work precedes Dispatch.
use super::*;
use crate::host::transition;
use crate::pipeline::{
    Translated,
    host::{
        Plan,
        ret_b::{Plane, RetBHost},
    },
};
use std::sync::atomic::AtomicBool;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
};

const RECORD_MAX: u64 = 8 * 1024 * 1024;
const ONE_GROUP: u64 = 32_768;
const VERTICES: u32 = 384;
const DIRECT_MASK: u64 = 0x0001_0001_0001_0001;

#[derive(Debug, PartialEq, Eq)]
struct Shape {
    bytes: u64,
    vertices: u32,
    retained: u64,
}

fn shape(groups: u32, prior: u64, quad_mask: Option<u64>) -> Option<Shape> {
    if !(1..=128).contains(&groups) || quad_mask.is_some_and(|m| m & DIRECT_MASK != DIRECT_MASK) {
        return None;
    }
    let bytes = u64::from(groups).checked_mul(ONE_GROUP)?;
    let vertices = groups.checked_mul(VERTICES)?;
    let retained = prior.checked_add(bytes)?;
    (retained <= RECORD_MAX).then_some(Shape {
        bytes,
        vertices,
        retained,
    })
}

fn raw_window(offset: u64, size: u64, available: u64, width: u64) -> bool {
    offset.is_multiple_of(16)
        && (4..=512 * 1024 * 1024).contains(&size)
        && size.is_multiple_of(4)
        && size <= available
        && offset.checked_add(size).is_some_and(|end| end <= width)
}

fn roots(offsets: &[(u8, u32)], constant: Option<u32>) -> Option<[u32; 16]> {
    let count = if constant.is_some() { 3 } else { 2 };
    if offsets.len() != count {
        return None;
    }
    let mut values = [0; 16];
    for (index, &(slot, offset)) in offsets.iter().enumerate() {
        if slot as usize != index || !offset.is_multiple_of(32) {
            return None;
        }
        values[8 + index] = offset;
    }
    if let Some(c) = constant {
        values[14] = c;
    }
    Some(values)
}

struct Inputs {
    user: [u32; 16],
    words: u32,
    views: D3D12_GPU_DESCRIPTOR_HANDLE,
}

struct RestoreStores(bool);
impl Drop for RestoreStores {
    fn drop(&mut self) {
        STORES.set(self.0);
    }
}

impl State {
    /// Reject malformed or missing guest tables before a single candidate dispatch.
    fn ret_b_tables_valid(&self, t: &Translated, plan: &Plan) -> bool {
        if self.heaps[0] == 0 || !plan.lists || plan.memory || plan.structures {
            return false;
        }
        let heap = crate::descriptor::heap(self.heaps[0] as This);
        if heap.samplers()
            || self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .any(|&h| crate::descriptor::heap(h as This).host().is_none())
        {
            return false;
        }
        for table in &plan.tables {
            let slot = usize::from(table.slot);
            let Some(&Root::Table(handle)) = self.graphics.get(slot) else {
                return false;
            };
            let Some(index) = heap.index(handle) else {
                return false;
            };
            if handle == 0
                || heap.handle(index) != Some(handle)
                || !table.every_slot
                || self.table_slots[0]
                    .get(slot)
                    .is_none_or(|s| s.table != handle || s.described == Described::None)
            {
                return false;
            }
            for u in &table.used {
                let Some(at) = handle.checked_add(4 * u64::from(u.table_offset_dwords)) else {
                    return false;
                };
                if at
                    .checked_add(4 * u64::from(u.dwords))
                    .is_none_or(|end| end > heap.end())
                {
                    return false;
                }
                let Some(view) = crate::descriptor::view(at) else {
                    return false;
                };
                match (u.kind, view) {
                    (ResourceType::Cbv, View::Constant(addr, n)) => {
                        let end = t
                            .host
                            .constant_reads
                            .iter()
                            .filter(|r| r.0 == u.slot && r.1 == u.table_offset_dwords)
                            .map(|r| r.2)
                            .max()
                            .unwrap_or(1);
                        if addr == 0 || n < end || addr.checked_add(u64::from(n)).is_none() {
                            return false;
                        }
                    }
                    (ResourceType::Srv, View::Shader(r, _))
                        if r != 0 && r != self.depth && !self.targets.contains(&r) => {}
                    (ResourceType::Srv, View::Placed(false, _, _)) => {}
                    _ => return false,
                }
            }
        }
        true
    }

    fn ret_b_inputs(&mut self, list: &HostList, t: &Translated, plan: &Plan) -> Option<Inputs> {
        let words = t.host.user_data_dwords();
        let constant = match words {
            12 => None,
            16 => {
                let Root::Constants(c) = self.graphics.get(4)? else {
                    return None;
                };
                Some(*c.get(1)?)
            }
            _ => return None,
        };
        let mut made = Vec::with_capacity(3);
        let views = {
            let _restore = RestoreStores(STORES.replace(false));
            self.table_lists(list, t, plan, false, &mut made)?
        };
        if views.ptr == 0 {
            return None;
        }
        Some(Inputs {
            user: roots(&made, constant)?,
            words,
            views,
        })
    }

    /// t3 is exposed only via a bounded descriptor, never an unchecked root address.
    fn ret_b_stream(&mut self, list: &HostList) -> Option<(ID3D12Resource, u64, u64)> {
        let &Root::View(address, size) = self.graphics.get(3)? else {
            return None;
        };
        if address == 0
            || address.checked_add(size).is_none()
            || size < 4
            || crate::shadow::in_null_page(address)
        {
            return None;
        }
        if let Some((buffer, offset, left)) = self.upload_buffer_view(list, address) {
            // SAFETY: this recording retains the live upload allocation.
            let desc = unsafe { buffer.GetDesc() };
            return raw_window(offset, size, left, desc.Width).then_some((buffer, offset, size));
        }
        let s = self
            .memo
            .find_ref(address, size, Asker::RootSrv)?
            .clone();
        let offset = s.offset(address);
        let (width, flags) = s.host_shape();
        if flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
            || !raw_window(offset, size, s.left(address), width)
        {
            return None;
        }
        refresh_root_srv(list, &s, address, size, s.left(address));
        Some((s.buffer.clone(), offset, size))
    }

    fn ret_b_targets(&self, p: &RetBHost) -> bool {
        let [view] = self.target_views.as_slice() else {
            return false;
        };
        if !self.targets_set
            || self.target_handles.len() != 1
            || self.targets.as_slice() != [view.resource as usize]
            || self.depth != 0
            || self.depth_handle != 0
            || self.depth_view.is_some()
            || p.depth_format.0 != 0
            || self.viewports.len() != 1
            || self.scissors.len() != 1
        {
            return false;
        }
        let Some(texture) = crate::resource::host_resource(view.resource) else {
            return false;
        };
        // SAFETY: the RTV's live object. A typed view may bind a typeless backing.
        let desc = unsafe { texture.GetDesc() };
        let format = view.desc().map_or(desc.Format, |d| {
            if d.Format.0 == 0 {
                desc.Format
            } else {
                d.Format
            }
        });
        let viewport = self.viewports[0];
        let scissor = self.scissors[0];
        format == p.color_format
            && desc.SampleDesc.Count == 1
            && desc.SampleDesc.Quality == 0
            && viewport.Width.is_finite()
            && viewport.Height.is_finite()
            && viewport.Width > 0.0
            && viewport.Height > 0.0
            && scissor.left < scissor.right
            && scissor.top < scissor.bottom
    }

    fn ensure_ret_b_heaps(&mut self, list: &HostList) {
        if self.host_heaps != self.heaps {
            let mut heaps = [None, None];
            let mut count = 0usize;
            for &h in &self.heaps {
                if h != 0
                    && let Some(host) = crate::descriptor::heap(h as This).host()
                {
                    list.keep(&host.heap);
                    heaps[count] = Some(host.heap.clone());
                    count += 1;
                }
            }
            // SAFETY: an open list and shader-visible heaps.
            unsafe { list.list.SetDescriptorHeaps(&heaps[..count]) };
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
    }

    fn ret_b_record(
        &mut self,
        list: &HostList,
        groups: u32,
        p: &RetBHost,
        phase: &mut &'static str,
    ) -> Option<()> {
        *phase = "group count, mask, or recording scratch cap";
        let shape = shape(groups, self.ret_b_bytes, self.quad_mask)?;
        *phase = "recording state or target";
        if self.part != 0
            || self.tables_gone
            || list.queries().open()
            || !self.ret_b_targets(p)
        {
            return None;
        }
        *phase = "pixel translation";
        let pixel = p.pixel.unpromoted_translated(false)?;
        *phase = "input tables, descriptor bounds, or alias";
        if !self.ret_b_tables_valid(&p.producer, &p.producer_plan)
            || !self.ret_b_tables_valid(pixel, &p.pixel_plan)
        {
            return None;
        }
        *phase = "active internal pass";
        if list.pass_state_left() {
            self.set_again(list);
            return None;
        }
        CAST_USE.with_borrow_mut(CastUse::clear);
        *phase = "t3 unsized, missing, or unaligned";
        let (stream, offset, len) = self.ret_b_stream(list)?;
        *phase = "geometry graphics roots";
        let cs = self.ret_b_inputs(list, &p.producer, &p.producer_plan)?;
        *phase = "pixel graphics roots";
        let ps = self.ret_b_inputs(list, pixel, &p.pixel_plan)?;
        *phase = "view shifts or targets changed";
        let shifts = self.view_shifts(list)?;
        if shifts == 0 || !shifts.is_multiple_of(4) || list.queries().open() || !self.ret_b_targets(p) {
            return None;
        }
        *phase = "scratch allocation";
        let scratch = crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, shape.bytes)?;
        let heap = self.heaps[0];
        let vh = crate::descriptor::heap(heap as This).host()?;
        *phase = "dynamic view slots";
        let base = vh.dynamic(3)?;
        self.dynamic.push((heap, base, 3));
        vh.raw_at(base, &stream, offset, len);
        vh.raw_uav_at(base + 1, &scratch, 0, shape.bytes);
        vh.raw_at(base + 2, &scratch, 0, shape.bytes);
        let [geometry, dest, source] = [base, base + 1, base + 2].map(|n| vh.gpu_handle(n));
        if [geometry, dest, source].iter().any(|v| v.ptr == 0) {
            return None;
        }
        *phase = "post-resolution state";
        self.targets_used(list);
        if list.pass_state_left() {
            self.set_again(list);
            return None;
        }
        *phase = "recording";
        self.ensure_ret_b_heaps(list);
        self.ret_b_bytes = shape.retained;
        list.keep_pair(&p.cs, &p.cs_root);
        list.keep_pair(&p.gfx, &p.gfx_root);
        list.keep_pair(&scratch, &stream);
        let l = &list.list;
        // SAFETY: all checks and allocations succeeded before the first transition.
        unsafe {
            l.ResourceBarrier(&[transition(
                &scratch,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            l.SetComputeRootSignature(&p.cs_root);
            l.SetPipelineState(&p.cs);
            l.SetComputeRoot32BitConstants(0, cs.words, cs.user.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, cs.views);
            l.SetComputeRootShaderResourceView(2, shifts);
            l.SetComputeRootDescriptorTable(3, geometry);
            l.SetComputeRootDescriptorTable(4, dest);
            l.Dispatch(groups, 1, 1);
            l.ResourceBarrier(&[transition(
                &scratch,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            l.SetGraphicsRootSignature(&p.gfx_root);
            l.SetPipelineState(&p.gfx);
            l.SetGraphicsRoot32BitConstants(0, ps.words, ps.user.as_ptr().cast(), 0);
            l.SetGraphicsRootDescriptorTable(1, ps.views);
            l.SetGraphicsRootShaderResourceView(2, shifts);
            l.SetGraphicsRootDescriptorTable(3, source);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            l.DrawInstanced(shape.vertices, 1, 0, 0);
            l.ResourceBarrier(&[transition(
                &scratch,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        // Invalidate IA topology cache before replay, then mark state dirty after private PSOs.
        self.topology_set = false;
        self.after_foreign(list);
        Some(())
    }

    pub(super) fn ret_b_missing(&mut self, list: &HostList, groups: u32) -> bool {
        let Some(bundle) = crate::pipeline::ret_b_ready(self.pipeline as This) else {
            return false;
        };
        let mut phase = "entry";
        let ok = self
            .ret_b_record(list, groups, &bundle, &mut phase)
            .is_some();
        static SEEN: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
        let plane = if bundle.plane == Plane::Color { 0 } else { 1 };
        if !SEEN[2 * plane + usize::from(ok)].swap(true, Ordering::Relaxed) {
            tracing::info!(
                plane = ?bundle.plane,
                groups,
                recorded = ok,
                phase,
                "RET-B: bounded alternative reticle draw"
            );
        }
        if ok {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        ok
    }
}
