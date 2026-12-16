//! HDR scene-colour mid-frame snapshots and delta guides for DLSS Ray Reconstruction
//! (ported from `darner` `c1df03ce7`, adapted to `larp-gpu`):
//!
//! 1. `DLSSD.ColorBeforeTransparency` (`LARP_RR_BEFORE_TRANSPARENCY=all|particles|off`):
//!    bit-exact same-format (`R16G16B16A16_FLOAT`) snapshot of the upscaler's HDR scene-colour
//!    target taken right before forward transparency draws (all forward alpha/glass/particles in
//!    `all` mode, or dual-source/particle alpha draws only in `particles` mode).
//! 2. `DLSSD.DepthOfFieldGuide` (`LARP_RR_DOF_GUIDE=1|0`):
//!    single-channel `R16_FLOAT` luminance delta `(r + 2g + b) / 4` between the HDR colour before
//!    and after the render-resolution depth-of-field composite (`crate::dof::Role::Composite`).
//! 3. `DLSSD.ScreenSpaceSubsurfaceScatteringGuide` (`LARP_RR_SSS_GUIDE=1|0`):
//!    single-channel `R16_FLOAT` luminance delta between the HDR colour before the first
//!    subsurface-scattering resolve tile draw and after the last resolve draw on that list.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::{HostPipeline, RrPassKind};

/// Snapshot ring depth per channel (keeps in-flight GPU frames disjoint).
const RING: usize = 4;
/// Maximum entries retained in the pending/submitted tables per channel.
const MAX_ENTRIES: usize = 16;
/// Descriptor heaps in turn for luminance-diff dispatches (keeps frames in flight disjoint).
const HEAPS: usize = 16;
/// Views per heap: 2 SRVs (`before`, `after`) + 1 UAV (`guide_out`).
const VIEWS: u32 = 3;

macro_rules! once {
    ($level:ident, $($arg:tt)+) => {{
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::$level!($($arg)+);
        }
    }};
}

/// Cut point for `DLSSD.ColorBeforeTransparency`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransparencyCut {
    /// Disabled (`0`, `off`, `false`, `no`).
    Off,
    /// Snapshot before all forward alpha draws (glass/alpha meshes and particles).
    All,
    /// Snapshot after glass/alpha meshes, right before particle / dual-source alpha draws.
    Particles,
}

fn parse_transparency_cut(value: Option<&str>) -> TransparencyCut {
    let Some(v) = value else {
        return TransparencyCut::All;
    };
    match v.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => TransparencyCut::Off,
        "particles" | "ptfx" | "vfx" => TransparencyCut::Particles,
        _ => TransparencyCut::All,
    }
}

pub(crate) fn transparency_cut() -> TransparencyCut {
    static CUT: OnceLock<TransparencyCut> = OnceLock::new();
    *CUT.get_or_init(|| {
        let cut = parse_transparency_cut(std::env::var("LARP_RR_BEFORE_TRANSPARENCY").ok().as_deref());
        tracing::info!(cut = ?cut, "Ray Reconstruction: ColorBeforeTransparency mode (LARP_RR_BEFORE_TRANSPARENCY)");
        cut
    })
}

fn parse_flag_default_on(name: &str) -> bool {
    !std::env::var(name)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

pub(crate) fn dof_guide_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_flag_default_on("LARP_RR_DOF_GUIDE"))
}

pub(crate) fn sss_guide_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_flag_default_on("LARP_RR_SSS_GUIDE"))
}

/// Whether draw-time HDR colour-buffer hooks should run.
#[inline]
pub(crate) fn wanted() -> bool {
    crate::gbuffer::watching()
        && COLOR_SERIAL.load(Relaxed) != 0
        && (transparency_cut() != TransparencyCut::Off || dof_guide_enabled() || sss_guide_enabled())
}

/// Host-texture serial of the title's upscaler HDR `Color` target.
static COLOR_SERIAL: AtomicU64 = AtomicU64::new(0);

/// Records the host-texture serial of the upscaler's HDR `Color` input at `dlss::dispatch`.
pub(crate) fn note_color(color_title: This) {
    if let Some(serial) = crate::resource::host_copy_made(color_title).map(|h| h.texture.as_raw() as u64)
        && COLOR_SERIAL.swap(serial, Relaxed) != serial
    {
        tracing::info!(serial, "Ray Reconstruction: tracking HDR colour target for optional guides");
    }
}

/// Per-list snapshot ids carried by [`HostList`] and promoted on submission.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ListSnapshots {
    pub before_transp: u64,
    pub before_dof: u64,
    pub after_dof: u64,
    pub before_sss: u64,
    pub after_sss: u64,
}

impl ListSnapshots {
    pub(crate) fn is_empty(self) -> bool {
        self.before_transp == 0
            && self.before_dof == 0
            && self.after_dof == 0
            && self.before_sss == 0
            && self.after_sss == 0
    }
}

/// A recorded copy of the HDR scene-colour buffer.
#[derive(Clone)]
struct Snapshot {
    id: u64,
    list_id: u64,
    frame: u64,
    color_serial: u64,
    /// Primary depth host-texture serial bound at the draw (0 when none or non-primary).
    depth_serial: u64,
    size: [u32; 2],
    format: i32,
    texture: ID3D12Resource,
}

struct Ring {
    size: [u32; 2],
    format: i32,
    textures: [ID3D12Resource; RING],
}

struct Channel {
    next_id: AtomicU64,
    ring: Mutex<Option<Ring>>,
    pending: Mutex<Vec<Snapshot>>,
    submitted: Mutex<Vec<Snapshot>>,
}

/// Lookup criteria for selecting a frame-matched HDR snapshot.
#[derive(Clone, Copy)]
struct MatchKey {
    color_serial: u64,
    depth_serial: u64,
    render: [u32; 2],
    format: i32,
    now: u64,
    fresh: u64,
}

impl Channel {
    const fn new() -> Self {
        Self {
            next_id: AtomicU64::new(0),
            ring: Mutex::new(None),
            pending: Mutex::new(Vec::new()),
            submitted: Mutex::new(Vec::new()),
        }
    }

    fn alloc_slot(&self, src: &ID3D12Resource, id: u64) -> Option<(ID3D12Resource, [u32; 2], i32)> {
        // SAFETY: live D3D12 texture.
        let desc = unsafe { src.GetDesc() };
        let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && desc.DepthOrArraySize == 1
            && desc.MipLevels == 1
            && desc.SampleDesc.Count == 1;
        if !plain {
            return None;
        }
        let size = [desc.Width as u32, desc.Height];
        let format = desc.Format.0;
        let mut guard = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|r| r.size != size || r.format != format) {
            let device = &crate::host::host()?.device;
            let mut ours = desc;
            ours.Flags = D3D12_RESOURCE_FLAG_NONE;
            ours.Alignment = 0;
            let rest = crate::rrdecode::READ;
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut made = Vec::with_capacity(RING);
            for _ in 0..RING {
                let mut res: Option<ID3D12Resource> = None;
                // SAFETY: plain committed texture matching source format and dimensions.
                unsafe {
                    device
                        .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &ours, rest, None, &mut res)
                        .ok()?;
                }
                made.push(res?);
            }
            let textures: [ID3D12Resource; RING] = made.try_into().ok()?;
            *guard = Some(Ring { size, format, textures });
        }
        let textures = &guard.as_ref()?.textures;
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let busy = |t: &ID3D12Resource| {
            let at = t.as_raw() as usize;
            pending.iter().chain(submitted.iter()).any(|s| s.texture.as_raw() as usize == at)
        };
        for offset in 0..RING {
            let idx = (id as usize + offset) % RING;
            if !busy(&textures[idx]) {
                return Some((textures[idx].clone(), size, format));
            }
        }
        let idx = (id as usize) % RING;
        Some((textures[idx].clone(), size, format))
    }

    fn record_copy(
        &self,
        list: &HostList,
        target: This,
        color_serial: u64,
        depth_serial: u64,
    ) -> u64 {
        let Some(host_texture) = crate::resource::host_copy(target) else { return 0 };
        let Some(layout) = list.layout_now(&host_texture) else { return 0 };
        let src = &host_texture.texture;
        let id = self.next_id.fetch_add(1, Relaxed) + 1;
        let Some((dst, size, format)) = self.alloc_slot(src, id) else { return 0 };
        let rest = crate::rrdecode::READ;
        let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let [to, back] = crate::barriers::around(src, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE);
        crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
        // SAFETY: `list` is open; `src` is in COPY_SOURCE via enhanced barrier; `dst` rests in
        // `rrdecode::READ` and is bracketed into COPY_DEST and back; formats and sizes match.
        unsafe {
            list.list.ResourceBarrier(&[crate::host::transition(&dst, rest, copy_dest)]);
            list.list.CopyResource(&dst, src);
            list.list.ResourceBarrier(&[crate::host::transition(&dst, copy_dest, rest)]);
        }
        crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));
        list.keep(&dst);
        list.hold(Box::new(host_texture));

        let snap = Snapshot {
            id,
            list_id: list.id(),
            frame: crate::queue::presented() + 1,
            color_serial,
            depth_serial,
            size,
            format,
            texture: dst,
        };
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        while pending.len() >= MAX_ENTRIES {
            pending.remove(0);
        }
        pending.push(snap);
        id
    }

    fn promote(&self, id: u64) {
        if id == 0 {
            return;
        }
        let moved = {
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            pending.iter().position(|s| s.id == id).map(|i| pending.remove(i))
        };
        if let Some(snap) = moved {
            let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
            while submitted.len() >= MAX_ENTRIES {
                submitted.remove(0);
            }
            submitted.push(snap);
        }
    }

    fn find_by_id(&self, id: u64) -> Option<Snapshot> {
        if id == 0 {
            return None;
        }
        if let Some(s) = self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|s| s.id == id) {
            return Some(s.clone());
        }
        self.submitted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .rev()
            .find(|s| s.id == id)
            .cloned()
    }

    fn select(&self, same_list_id: u64, key: MatchKey) -> Option<Snapshot> {
        if let Some(s) = self.find_by_id(same_list_id)
            && s.color_serial == key.color_serial
            && s.size == key.render
            && s.format == key.format
        {
            return Some(s);
        }
        let min_frame = key.now.saturating_sub(key.fresh);
        let max_frame = key.now.saturating_add(2);
        let fits = |s: &Snapshot| {
            s.color_serial == key.color_serial
                && s.size == key.render
                && s.format == key.format
                && (min_frame..=max_frame).contains(&s.frame)
        };
        let submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if key.depth_serial != 0 {
            if let Some(s) = submitted.iter().rev().find(|s| fits(s) && s.depth_serial == key.depth_serial) {
                return Some(s.clone());
            }
            if let Some(s) = pending.iter().rev().find(|s| fits(s) && s.depth_serial == key.depth_serial) {
                return Some(s.clone());
            }
        }
        submitted
            .iter()
            .rev()
            .find(|s| fits(s))
            .or_else(|| pending.iter().rev().find(|s| fits(s)))
            .cloned()
    }

    fn select_pair(
        before: &Channel,
        after: &Channel,
        same_ids: [u64; 2],
        key: MatchKey,
    ) -> Option<(Snapshot, Snapshot)> {
        if same_ids[0] != 0
            && same_ids[1] != 0
            && let (Some(b), Some(a)) = (before.find_by_id(same_ids[0]), after.find_by_id(same_ids[1]))
            && b.color_serial == key.color_serial
            && a.color_serial == key.color_serial
            && b.size == key.render
            && a.size == key.render
        {
            return Some((b, a));
        }
        let min_frame = key.now.saturating_sub(key.fresh);
        let max_frame = key.now.saturating_add(2);
        let fits = |s: &Snapshot| {
            s.color_serial == key.color_serial
                && s.size == key.render
                && (min_frame..=max_frame).contains(&s.frame)
        };
        let a_sub = after.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let a_pen = after.pending.lock().unwrap_or_else(|e| e.into_inner());
        let b_sub = before.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let b_pen = before.pending.lock().unwrap_or_else(|e| e.into_inner());
        let match_before = |a: &Snapshot| {
            b_sub
                .iter()
                .rev()
                .chain(b_pen.iter().rev())
                .find(|b| fits(b) && b.list_id == a.list_id && b.frame == a.frame)
                .cloned()
        };
        for a in a_sub.iter().rev().chain(a_pen.iter().rev()) {
            if fits(a)
                && let Some(b) = match_before(a)
            {
                return Some((b, a.clone()));
            }
        }
        None
    }
}

static BEFORE_TRANSP: Channel = Channel::new();
static BEFORE_DOF: Channel = Channel::new();
static AFTER_DOF: Channel = Channel::new();
static BEFORE_SSS: Channel = Channel::new();
static AFTER_SSS: Channel = Channel::new();

fn depth_serial_of(depth: usize) -> u64 {
    if depth == 0 {
        return 0;
    }
    crate::resource::host_copy_made(depth as This).map_or(0, |h| h.texture.as_raw() as u64)
}

#[inline]
fn matching_color_target(targets: &[usize]) -> Option<(This, u64)> {
    let &[target] = targets else { return None };
    let expected = COLOR_SERIAL.load(Relaxed);
    if expected == 0 || target == 0 {
        return None;
    }
    let serial = crate::resource::host_copy_made(target as This)?.texture.as_raw() as u64;
    (serial == expected).then_some((target as This, serial))
}

/// Called from `draw.rs` right before a draw/mesh/indirect-draw into `targets`.
/// Returns `true` if a post-draw snapshot (`after_dof`) must be taken immediately after the draw.
pub(crate) fn before_draw(
    list: &HostList,
    targets: &[usize],
    depth: usize,
    pipeline: &HostPipeline,
) -> bool {
    if !wanted() {
        return false;
    }
    let Some((target, color_serial)) = matching_color_target(targets) else {
        return false;
    };
    let kind = pipeline.rr_pass;

    if kind != RrPassKind::SssResolve {
        let sss_target = list.take_rr_sss_target();
        if sss_target != 0 && sss_guide_enabled() {
            let id = AFTER_SSS.record_copy(list, sss_target as This, color_serial, 0);
            if id != 0 {
                list.mark_rr_after_sss(id);
            }
        }
    }

    match kind {
        RrPassKind::SssResolve => {
            if sss_guide_enabled() {
                if list.rr_before_sss() == 0 {
                    let id = BEFORE_SSS.record_copy(list, target, color_serial, 0);
                    if id != 0 {
                        list.mark_rr_before_sss(id);
                    }
                }
                list.set_rr_sss_target(target as usize);
            }
            false
        }
        RrPassKind::DofComposite => {
            if dof_guide_enabled() {
                let id = BEFORE_DOF.record_copy(list, target, color_serial, 0);
                if id != 0 {
                    list.mark_rr_before_dof(id);
                    return true;
                }
            }
            false
        }
        RrPassKind::MeshAlpha | RrPassKind::ParticleAlpha => {
            let cut = transparency_cut();
            let trigger = match cut {
                TransparencyCut::Off => false,
                TransparencyCut::All => true,
                TransparencyCut::Particles => kind == RrPassKind::ParticleAlpha,
            };
            if trigger && list.rr_before_transp() == 0 {
                let depth_serial = depth_serial_of(depth);
                let id = BEFORE_TRANSP.record_copy(list, target, color_serial, depth_serial);
                if id != 0 {
                    list.mark_rr_before_transp(id);
                    once!(
                        info,
                        cut = ?cut,
                        pass = ?kind,
                        pipeline = %pipeline.name,
                        "Ray Reconstruction: captured ColorBeforeTransparency snapshot"
                    );
                }
            }
            false
        }
        RrPassKind::Other => false,
    }
}

/// Called from `draw.rs` immediately after a DoF composite draw that requested a post-draw snapshot.
pub(crate) fn after_dof_draw(list: &HostList, targets: &[usize]) {
    let Some((target, color_serial)) = matching_color_target(targets) else {
        return;
    };
    let id = AFTER_DOF.record_copy(list, target, color_serial, 0);
    if id != 0 {
        list.mark_rr_after_dof(id);
        once!(info, "Ray Reconstruction: captured pre/post DoF HDR colour snapshots");
    }
}

/// Called from `list.rs` right before closing a host list: flushes any pending `after_sss` copy.
pub(crate) fn before_list_close(list: &HostList) {
    let sss_target = list.take_rr_sss_target();
    if sss_target == 0 || !sss_guide_enabled() {
        return;
    }
    let color_serial = COLOR_SERIAL.load(Relaxed);
    if color_serial == 0 {
        return;
    }
    let id = AFTER_SSS.record_copy(list, sss_target as This, color_serial, 0);
    if id != 0 {
        list.mark_rr_after_sss(id);
        once!(info, "Ray Reconstruction: captured pre/post SSS HDR colour snapshots");
    }
}

/// Called from `host.rs` when a host command list is submitted to the GPU queue.
pub(crate) fn submitted(snaps: ListSnapshots) {
    if snaps.is_empty() {
        return;
    }
    BEFORE_TRANSP.promote(snaps.before_transp);
    BEFORE_DOF.promote(snaps.before_dof);
    AFTER_DOF.promote(snaps.after_dof);
    BEFORE_SSS.promote(snaps.before_sss);
    AFTER_SSS.promote(snaps.after_sss);
}

const DIFF_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=1))"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float epsilon;
    uint flags;
};
Texture2D<float4> before_tex : register(t0);
Texture2D<float4> after_tex : register(t1);
RWTexture2D<float> guide_out : register(u0);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) {
        return;
    }
    float3 b = before_tex[id.xy].rgb;
    float3 a = after_tex[id.xy].rgb;
    float3 d = a - b;
    float lum = (d.r + 2.0 * d.g + d.b) * 0.25;
    if (!isfinite(lum) || abs(lum) <= epsilon) {
        lum = 0.0;
    }
    guide_out[id.xy] = lum;
}
"#;

struct DiffPipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
// SAFETY: immutable D3D12 objects created once and read during command recording.
unsafe impl Send for DiffPipeline {}
// SAFETY: as above.
unsafe impl Sync for DiffPipeline {}

fn diff_pipeline(device: &ID3D12Device) -> Result<&'static DiffPipeline, String> {
    static MADE: OnceLock<Result<DiffPipeline, String>> = OnceLock::new();
    MADE.get_or_init(|| {
        let code = crate::host::compile(DIFF_SOURCE, s!("main"), s!("cs_5_1"))
            .map_err(|e| format!("colour guide diff shader: {e}"))?;
        let bytes = code.as_slice();
        // SAFETY: compiled root signature and compute bytecode blob.
        unsafe {
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, bytes)
                .map_err(|e| format!("colour guide diff root: {e}"))?;
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .map_err(|e| format!("colour guide diff pso: {e}"))?;
            Ok(DiffPipeline { root, pso })
        }
    })
    .as_ref()
    .map_err(Clone::clone)
}

pub(crate) fn make_uav_texture(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: valid committed 2D texture description resting in `rrdecode::READ`.
    unsafe {
        device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, crate::rrdecode::READ, None, &mut out)
            .ok()?;
    }
    out
}

struct Heaps(Vec<ID3D12DescriptorHeap>);
// SAFETY: D3D12 descriptor heaps are free-threaded.
unsafe impl Send for Heaps {}
static HEAP_LIST: Mutex<Heaps> = Mutex::new(Heaps(Vec::new()));
static NEXT_HEAP: AtomicUsize = AtomicUsize::new(0);

fn next_heap(device: &ID3D12Device) -> Option<ID3D12DescriptorHeap> {
    let mut list = HEAP_LIST.lock().unwrap_or_else(|e| e.into_inner());
    if list.0.is_empty() {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: VIEWS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        for _ in 0..HEAPS {
            // SAFETY: valid shader-visible descriptor heap description.
            let h: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc) }.ok()?;
            list.0.push(h);
        }
    }
    let idx = NEXT_HEAP.fetch_add(1, Relaxed) % list.0.len();
    Some(list.0[idx].clone())
}

fn run_luminance_diff(
    host: &HostList,
    render: [u32; 2],
    before: &ID3D12Resource,
    after: &ID3D12Resource,
    cache: &Mutex<Option<([u32; 2], ID3D12Resource)>>,
    label: &str,
) -> Option<ID3D12Resource> {
    let device = &crate::host::host()?.device;
    let pipe = match diff_pipeline(device) {
        Ok(p) => p,
        Err(why) => {
            once!(warn, label, %why, "Ray Reconstruction: luminance diff pipeline unavailable");
            return None;
        }
    };
    let output = {
        let mut slot = cache.lock().unwrap_or_else(|e| e.into_inner());
        match slot.as_ref() {
            Some((size, tex)) if *size == render => tex.clone(),
            _ => {
                let tex = make_uav_texture(device, render, DXGI_FORMAT_R16_FLOAT)?;
                *slot = Some((render, tex.clone()));
                tex
            }
        }
    };
    let heap = next_heap(device)?;
    // SAFETY: `before` and `after` are live textures resting in `rrdecode::READ`; `output` is
    // our `R16_FLOAT` texture resting in `rrdecode::READ`; `heap` is a disjoint descriptor heap.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let base = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base.ptr + i * step };
        let before_fmt = before.GetDesc().Format;
        let after_fmt = after.GetDesc().Format;
        let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        device.CreateShaderResourceView(before, Some(&srv(before_fmt)), at(0));
        device.CreateShaderResourceView(after, Some(&srv(after_fmt)), at(1));
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R16_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
        };
        device.CreateUnorderedAccessView(&output, None, Some(&uav), at(2));

        let rest = crate::rrdecode::READ;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let words: [u32; 4] = [render[0], render[1], 1e-6f32.to_bits(), 0];
        let list = &host.list;
        list.ResourceBarrier(&[crate::host::transition(&output, rest, write)]);
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&pipe.root);
        list.SetPipelineState(&pipe.pso);
        list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        list.Dispatch(render[0].div_ceil(8), render[1].div_ceil(8), 1);
        list.ResourceBarrier(&[crate::host::transition(&output, write, rest)]);
        host.keep(before);
        host.keep(after);
        host.keep(&output);
    }
    Some(output)
}

static DOF_OUT: Mutex<Option<([u32; 2], ID3D12Resource)>> = Mutex::new(None);
static SSS_OUT: Mutex<Option<([u32; 2], ID3D12Resource)>> = Mutex::new(None);

/// Prepared optional HDR-derived guides for one Ray Reconstruction dispatch.
pub(crate) struct Prepared {
    pub color_before_transparency: Option<ID3D12Resource>,
    pub dof_guide: Option<ID3D12Resource>,
    pub sss_guide: Option<ID3D12Resource>,
}

/// Gathers `ColorBeforeTransparency`, `DepthOfFieldGuide`, and `ScreenSpaceSubsurfaceScatteringGuide`
/// at `dlss::dispatch` time for `color_title` and `depth_title`.
pub(crate) fn prepare(
    host: &HostList,
    color_title: This,
    color_host: &ID3D12Resource,
    depth_title: usize,
    render: [u32; 2],
    fresh: u64,
) -> Prepared {
    note_color(color_title);
    let color_serial = COLOR_SERIAL.load(Relaxed);
    if color_serial == 0 {
        return Prepared { color_before_transparency: None, dof_guide: None, sss_guide: None };
    }
    // SAFETY: live D3D12 texture.
    let color_format = unsafe { color_host.GetDesc().Format.0 };
    let depth_serial = depth_serial_of(depth_title);
    let now = crate::queue::presented() + 1;

    let key = MatchKey {
        color_serial,
        depth_serial,
        render,
        format: color_format,
        now,
        fresh,
    };

    let color_before_transparency = if transparency_cut() != TransparencyCut::Off {
        BEFORE_TRANSP.select(host.rr_before_transp(), key).map(|s| {
            host.keep(&s.texture);
            once!(info, "Ray Reconstruction: tagged DLSSD.ColorBeforeTransparency");
            s.texture
        })
    } else {
        None
    };

    let dof_guide = if dof_guide_enabled() {
        Channel::select_pair(
            &BEFORE_DOF,
            &AFTER_DOF,
            [host.rr_before_dof(), host.rr_after_dof()],
            key,
        )
        .and_then(|(b, a)| {
            crate::cardzones::own(host, "layer: RR DoF guide");
            let tex = run_luminance_diff(host, render, &b.texture, &a.texture, &DOF_OUT, "dof")?;
            once!(info, "Ray Reconstruction: tagged DLSSD.DepthOfFieldGuide");
            Some(tex)
        })
    } else {
        None
    };

    let sss_guide = if sss_guide_enabled() {
        Channel::select_pair(
            &BEFORE_SSS,
            &AFTER_SSS,
            [host.rr_before_sss(), host.rr_after_sss()],
            key,
        )
        .and_then(|(b, a)| {
            crate::cardzones::own(host, "layer: RR SSS guide");
            let tex = run_luminance_diff(host, render, &b.texture, &a.texture, &SSS_OUT, "sss")?;
            once!(info, "Ray Reconstruction: tagged DLSSD.ScreenSpaceSubsurfaceScatteringGuide");
            Some(tex)
        })
    } else {
        None
    };

    Prepared { color_before_transparency, dof_guide, sss_guide }
}

#[cfg(test)]
mod tests {
    use super::{TransparencyCut, parse_transparency_cut};
    use windows::core::s;

    #[test]
    fn parses_transparency_cut_modes() {
        assert_eq!(parse_transparency_cut(None), TransparencyCut::All);
        assert_eq!(parse_transparency_cut(Some("all")), TransparencyCut::All);
        assert_eq!(parse_transparency_cut(Some("particles")), TransparencyCut::Particles);
        assert_eq!(parse_transparency_cut(Some("ptfx")), TransparencyCut::Particles);
        assert_eq!(parse_transparency_cut(Some("0")), TransparencyCut::Off);
        assert_eq!(parse_transparency_cut(Some("off")), TransparencyCut::Off);
    }

    #[cfg(windows)]
    #[test]
    fn compiles_luminance_diff_shader() {
        let bytecode = crate::host::compile(super::DIFF_SOURCE, s!("main"), s!("cs_5_1"))
            .expect("colour guide diff HLSL must compile");
        assert!(!bytecode.is_empty());
    }
}
