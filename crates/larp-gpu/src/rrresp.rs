//! `DLSSD.ResponsivityMask` guide for DLSS Ray Reconstruction (`LARP_RR_RESPONSIVITY`,
//! ported from `darner` `c1df03ce7`, adapted to `larp-gpu`).
//!
//! Single-channel `R16_FLOAT` render-resolution mask in `[-1, 1]` where `0` is neutral and
//! positive values boost temporal responsiveness (reducing ghosting/smearing on fast particles,
//! reactive VFX, and transparency). Combines the title's FidelityFX `reactive` (`0xD8`) and
//! `transparencyAndComposition` (`0x108`) masks.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::host::HostList;
use crate::object::This;

/// Default responsiveness weights (neutral `0.0`, scaled into `[0.0, 1.0]`).
const DEFAULT_MASK_SCALE: f32 = 0.75;
const DEFAULT_GLASS_SCALE: f32 = 0.50;
const HEAPS: usize = 16;
const VIEWS: u32 = 5;

macro_rules! once {
    ($level:ident, $($arg:tt)+) => {{
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::$level!($($arg)+);
        }
    }};
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Config {
    enabled: bool,
    mask_scale: f32,
    glass_scale: f32,
}

fn parse_config(value: Option<&str>) -> Config {
    let Some(raw) = value else {
        return Config { enabled: true, mask_scale: DEFAULT_MASK_SCALE, glass_scale: DEFAULT_GLASS_SCALE };
    };
    let s = raw.trim().to_ascii_lowercase();
    if matches!(s.as_str(), "0" | "off" | "false" | "no") {
        return Config { enabled: false, mask_scale: 0.0, glass_scale: 0.0 };
    }
    if matches!(s.as_str(), "1" | "on" | "true" | "yes" | "") {
        return Config { enabled: true, mask_scale: DEFAULT_MASK_SCALE, glass_scale: DEFAULT_GLASS_SCALE };
    }
    if let Ok(scale) = s.parse::<f32>()
        && scale.is_finite()
        && scale > 0.0
    {
        let scale = scale.clamp(0.0, 2.0);
        return Config {
            enabled: true,
            mask_scale: (DEFAULT_MASK_SCALE * scale).min(1.0),
            glass_scale: (DEFAULT_GLASS_SCALE * scale).min(1.0),
        };
    }
    Config { enabled: true, mask_scale: DEFAULT_MASK_SCALE, glass_scale: DEFAULT_GLASS_SCALE }
}

fn config() -> Config {
    static CFG: OnceLock<Config> = OnceLock::new();
    *CFG.get_or_init(|| {
        let cfg = parse_config(std::env::var("LARP_RR_RESPONSIVITY").ok().as_deref());
        tracing::info!(
            enabled = cfg.enabled,
            mask_scale = cfg.mask_scale,
            glass_scale = cfg.glass_scale,
            "Ray Reconstruction: ResponsivityMask config (LARP_RR_RESPONSIVITY)"
        );
        cfg
    })
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), DescriptorTable(SRV(t0, numDescriptors=4), UAV(u0, numDescriptors=1))"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    uint flags;
    float mask_scale;
    float glass_scale;
    uint reactive_w;
    uint reactive_h;
    uint transp_w;
};
Texture2D<float4> reactive_in : register(t0);
Texture2D<float4> transp_in : register(t1);
Texture2D<uint2> glass_layer_in : register(t2);
Texture2D<float> depth_in : register(t3);
RWTexture2D<float> resp_out : register(u0);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) {
        return;
    }
    float r = 0.0;
    if ((flags & 1u) != 0u) {
        uint2 rc = uint2(id.x * reactive_w / width, id.y * reactive_h / height);
        float v = saturate(reactive_in[rc].r);
        r = max(r, v * mask_scale);
    }
    if ((flags & 2u) != 0u) {
        uint tw, th;
        transp_in.GetDimensions(tw, th);
        if (tw > 0u && th > 0u) {
            uint2 tc = uint2(id.x * tw / width, id.y * th / height);
            float v = saturate(transp_in[tc].r);
            r = max(r, v * mask_scale);
        }
    }
    if ((flags & 4u) != 0u) {
        uint2 layer = glass_layer_in[id.xy];
        float glass_depth = asfloat(layer.y);
        float depth = depth_in[id.xy];
        if ((layer.x & 0xffffffu) != 0u && glass_depth > 0.0 && glass_depth >= depth * 0.999) {
            float roughness = (float)((layer.x >> 24) & 31u) / 31.0;
            float smudge = smoothstep(0.08, 0.40, roughness);
            r = max(r, smudge * glass_scale);
        }
    }
    resp_out[id.xy] = clamp(r, -1.0, 1.0);
}
"#;

struct Made {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
// SAFETY: immutable D3D12 pipeline objects read during command recording.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

fn made(device: &ID3D12Device) -> Result<&'static Made, String> {
    static MADE: OnceLock<Result<Made, String>> = OnceLock::new();
    MADE.get_or_init(|| {
        let code = crate::host::compile(SOURCE, s!("main"), s!("cs_5_1"))
            .map_err(|e| format!("responsivity mask: {e}"))?;
        let bytes = code.as_slice();
        // SAFETY: compiled root signature and compute bytecode blob.
        unsafe {
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, bytes)
                .map_err(|e| format!("responsivity mask root: {e}"))?;
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .map_err(|e| format!("responsivity mask pso: {e}"))?;
            Ok(Made { root, pso })
        }
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn readable_mask_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_R8_TYPELESS => Some(DXGI_FORMAT_R8_UNORM),
        DXGI_FORMAT_R8G8_UNORM | DXGI_FORMAT_R8G8_TYPELESS => Some(DXGI_FORMAT_R8G8_UNORM),
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_TYPELESS => Some(DXGI_FORMAT_R8G8B8A8_UNORM),
        DXGI_FORMAT_R16_FLOAT | DXGI_FORMAT_R16_TYPELESS => Some(DXGI_FORMAT_R16_FLOAT),
        DXGI_FORMAT_R16_UNORM => Some(DXGI_FORMAT_R16_UNORM),
        DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32_TYPELESS => Some(DXGI_FORMAT_R32_FLOAT),
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        DXGI_FORMAT_R11G11B10_FLOAT => Some(DXGI_FORMAT_R11G11B10_FLOAT),
        _ => None,
    }
}

struct BorrowedMask {
    host: std::sync::Arc<crate::resource::HostTexture>,
    format: DXGI_FORMAT,
    size: [u32; 2],
    layout: Option<u32>,
}

fn borrow_title_mask(list: &HostList, title: This) -> Option<BorrowedMask> {
    if title.is_null() {
        return None;
    }
    let host = crate::resource::host_copy(title)?;
    let layout = list.layout_now(&host)?;
    // SAFETY: live D3D12 texture.
    let desc = unsafe { host.texture.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.Width == 0 || desc.Height == 0 {
        return None;
    }
    let format = readable_mask_format(desc.Format)?;
    Some(BorrowedMask { host, format, size: [desc.Width as u32, desc.Height], layout: Some(layout) })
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

static OUTPUT: Mutex<Option<([u32; 2], ID3D12Resource)>> = Mutex::new(None);

/// Builds `DLSSD.ResponsivityMask` (`R16_FLOAT`, resting in `rrdecode::READ`) when at least one
/// input source (title reactive mask or title transparency mask) is present.
pub(crate) fn record(
    host: &HostList,
    render: [u32; 2],
    primary_depth: &ID3D12Resource,
    reactive_title: This,
    transparency_title: This,
) -> Option<ID3D12Resource> {
    let cfg = config();
    if !cfg.enabled {
        return None;
    }
    let reactive = borrow_title_mask(host, reactive_title);
    let transp = borrow_title_mask(host, transparency_title);
    let glass_layer: Option<ID3D12Resource> = None;

    let reactive_raw_fmt = crate::resource::host_copy_made(reactive_title).map_or(0, |h| {
        // SAFETY: live host texture.
        unsafe { h.texture.GetDesc().Format.0 }
    });
    let transp_raw_fmt = crate::resource::host_copy_made(transparency_title).map_or(0, |h| {
        // SAFETY: live host texture.
        unsafe { h.texture.GetDesc().Format.0 }
    });
    once!(
        info,
        reactive_null = reactive_title.is_null(),
        reactive_raw_fmt,
        has_reactive = reactive.is_some(),
        reactive_fmt = reactive.as_ref().map_or(0, |m| m.format.0),
        reactive_size = ?reactive.as_ref().map(|m| m.size),
        transp_null = transparency_title.is_null(),
        transp_raw_fmt,
        has_transparency = transp.is_some(),
        transp_fmt = transp.as_ref().map_or(0, |m| m.format.0),
        transp_size = ?transp.as_ref().map(|m| m.size),
        has_glass_layer = glass_layer.is_some(),
        "Ray Reconstruction: ResponsivityMask input sources"
    );

    let mut flags = 0u32;
    if reactive.is_some() {
        flags |= 1;
    }
    if transp.is_some() {
        flags |= 2;
    }
    if glass_layer.is_some() {
        flags |= 4;
    }
    if flags == 0 {
        return None;
    }

    let device = &crate::host::host()?.device;
    let pipe = match made(device) {
        Ok(p) => p,
        Err(why) => {
            once!(warn, %why, "Ray Reconstruction: ResponsivityMask pipeline unavailable");
            return None;
        }
    };
    let out = {
        let mut slot = OUTPUT.lock().unwrap_or_else(|e| e.into_inner());
        match slot.as_ref() {
            Some((size, tex)) if *size == render => tex.clone(),
            _ => {
                let tex = crate::rrcolor::make_uav_texture(device, render, DXGI_FORMAT_R16_FLOAT)?;
                *slot = Some((render, tex.clone()));
                tex
            }
        }
    };
    let heap = next_heap(device)?;

    let mut to_barriers = Vec::with_capacity(2);
    let mut back_barriers = Vec::with_capacity(2);
    if let Some(m) = &reactive
        && let Some(layout) = m.layout
    {
        let [to, back] = crate::barriers::around(
            &m.host.texture,
            crate::barriers::WHOLE,
            layout,
            crate::barriers::ACCESS_SHADER_RESOURCE,
        );
        to_barriers.push(to);
        back_barriers.push(back);
    }
    if let Some(m) = &transp
        && let Some(layout) = m.layout
    {
        let [to, back] = crate::barriers::around(
            &m.host.texture,
            crate::barriers::WHOLE,
            layout,
            crate::barriers::ACCESS_SHADER_RESOURCE,
        );
        to_barriers.push(to);
        back_barriers.push(back);
    }

    let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
        },
    };
    // SAFETY: disjoint descriptors; borrowed title masks are bracketed into ACCESS_SHADER_RESOURCE
    // and back; `out` rests in `rrdecode::READ`.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let base = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base.ptr + i * step };
        device.CreateShaderResourceView(
            reactive.as_ref().map(|m| &m.host.texture),
            Some(&srv(reactive.as_ref().map_or(DXGI_FORMAT_R8_UNORM, |m| m.format))),
            at(0),
        );
        device.CreateShaderResourceView(
            transp.as_ref().map(|m| &m.host.texture),
            Some(&srv(transp.as_ref().map_or(DXGI_FORMAT_R8_UNORM, |m| m.format))),
            at(1),
        );
        device.CreateShaderResourceView(
            glass_layer.as_ref(),
            Some(&srv(DXGI_FORMAT_R32G32_UINT)),
            at(2),
        );
        device.CreateShaderResourceView(
            primary_depth,
            Some(&srv(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)),
            at(3),
        );
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R16_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
        };
        device.CreateUnorderedAccessView(&out, None, Some(&uav), at(4));

        if !to_barriers.is_empty() {
            crate::barriers::record_textures(&host.list, &to_barriers);
        }
        let rest = crate::rrdecode::READ;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let words: [u32; 8] = [
            render[0],
            render[1],
            flags,
            cfg.mask_scale.to_bits(),
            cfg.glass_scale.to_bits(),
            reactive.as_ref().map_or(render[0], |m| m.size[0]),
            reactive.as_ref().map_or(render[1], |m| m.size[1]),
            transp.as_ref().map_or(render[0], |m| m.size[0]),
        ];
        let list = &host.list;
        list.ResourceBarrier(&[crate::host::transition(&out, rest, write)]);
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&pipe.root);
        list.SetPipelineState(&pipe.pso);
        list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        list.Dispatch(render[0].div_ceil(8), render[1].div_ceil(8), 1);
        list.ResourceBarrier(&[crate::host::transition(&out, write, rest)]);
        if !back_barriers.is_empty() {
            crate::barriers::record_textures(&host.list, &back_barriers);
        }
        host.keep(&out);
        if let Some(g) = &glass_layer {
            host.keep(g);
        }
    }
    if let Some(m) = reactive {
        host.hold(Box::new(m.host));
    }
    if let Some(m) = transp {
        host.hold(Box::new(m.host));
    }
    once!(info, "Ray Reconstruction: tagged DLSSD.ResponsivityMask");
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::{Config, DEFAULT_GLASS_SCALE, DEFAULT_MASK_SCALE, parse_config};
    use windows::core::s;

    #[test]
    fn parses_responsivity_config() {
        assert_eq!(
            parse_config(None),
            Config { enabled: true, mask_scale: DEFAULT_MASK_SCALE, glass_scale: DEFAULT_GLASS_SCALE }
        );
        assert!(!parse_config(Some("0")).enabled);
        assert!(!parse_config(Some("off")).enabled);
        let scaled = parse_config(Some("0.5"));
        assert!(scaled.enabled);
        assert!((scaled.mask_scale - DEFAULT_MASK_SCALE * 0.5).abs() < 1e-6);
        assert!((scaled.glass_scale - DEFAULT_GLASS_SCALE * 0.5).abs() < 1e-6);
    }

    #[cfg(windows)]
    #[test]
    fn compiles_responsivity_mask_shader() {
        let bytecode = crate::host::compile(super::SOURCE, s!("main"), s!("cs_5_1"))
            .expect("responsivity mask HLSL must compile");
        assert!(!bytecode.is_empty());
    }
}
