//! RET-B alternate host representation (credit: Guru#3934).
//! Replaces two problematic AMD RDNA 4 reticle mesh shader pipelines with
//! private in-memory compute + vertex shader PSOs while keeping AMD driver
//! crash protections intact. No D3D blobs are read, written or named here.
use super::*;
use larp_shader::emit::{HostShader, SLOT_SHIFTS, SLOT_TABLES, UserData};
use larp_shader::{Container, FourCC, HwStage, RootType};

const MESH: &str = "4cc64e0e379e2541432f68d50c56d5f117aaef7989bd48bb69ac40837540bc39";
const COLOR: &str = "bf445eb3943fccf8d8e0e0e04d6c0b6af34999a7fc976119ce74e37e352bf4aa";
const MASK: &str = "c4c920f5e1b3aed6886f7a1b769830a47f1da4b9655565d702aab1a4cdd458f0";
const RELAY: u8 = 247;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Plane {
    Color,
    Mask,
}

fn plane(key: &str, ps: &str) -> Option<Plane> {
    match (key, ps) {
        ("72e1239a2ae1e2d154d70f61968d01a4", COLOR) => Some(Plane::Color),
        ("ece0eb43e4bfacb0961ac6859b9b097b", MASK) => Some(Plane::Mask),
        _ => None,
    }
}

/// Graphics inputs are snapshotted independently; no substitution of the guest's compute roots.
pub(crate) struct RetBHost {
    pub(crate) plane: Plane,
    pub(crate) cs: ID3D12PipelineState,
    pub(crate) cs_root: ID3D12RootSignature,
    pub(crate) gfx: ID3D12PipelineState,
    pub(crate) gfx_root: ID3D12RootSignature,
    pub(crate) producer: Translated,
    pub(crate) producer_plan: Plan,
    pub(crate) pixel: Arc<Shader>,
    pub(crate) pixel_plan: Plan,
    pub(crate) depth_format: DXGI_FORMAT,
    pub(crate) color_format: DXGI_FORMAT,
}

// The only admitted metadata layouts. Guest table dwords 8..10 are not host root indices.
fn layout(t: &HostShader, producer: bool, which: Plane) -> bool {
    let color = !producer && which == Plane::Color;
    let table = |i: u32| UserData {
        index: 8 + i,
        slot: i as u8,
        root: RootType::Table,
        dword: 0,
    };
    let users = [
        table(0),
        table(1),
        table(2),
        UserData {
            index: 14,
            slot: 4,
            root: RootType::Constants,
            dword: 1,
        },
    ];
    if t.user_data.as_slice() != &users[..if color { 4 } else { 2 }]
        || ROOT_CBV_SPACE != 1
        || USER_DATA_SPACE != 0
        || SAMPLER_SPACE != 0
        || SLOT_TABLES != 252
        || SLOT_SHIFTS != 253
        || !t.root_cbvs.is_empty()
        || !t.root_indexed_views.is_empty()
        || !t.half_views.is_empty()
        || t.half_accesses != 0
        || t.lds_meetings != [0, 0]
        || t.dxil.len() < 32
        || !t.dxil.starts_with(b"DXBC")
    {
        return false;
    }
    if producer {
        return t.stage == HwStage::Cs
            && t.root_srvs == [252, 253, 3]
            && t.root_uavs == [RELAY]
            && t.samplers.is_empty()
            && t.static_samplers.is_empty()
            && t.slot_views.is_empty()
            && t.constant_reads == [(1, 56, 416, 0), (1, 64, 4, 0)];
    }
    let views = [(0, 159), (0, 167), (0, 186), (0, 189), (0, 210)];
    let constants = [(1, 64, 4, 0), (2, 0, 100, 0)];
    t.stage == HwStage::Ps
        && t.root_srvs == [252, 253]
        && t.root_uavs.is_empty()
        && t.samplers == [[146, 12582912, 335544320, 0], [0, 12582912, 335544320, 0]]
        && t.static_samplers.len() == 2
        && t.static_samplers.iter().enumerate().all(|(i, s)| {
            s.filter == 0
                && s.address == [if i == 0 { 3 } else { 1 }; 3]
                && s.mip_lod_bias.to_bits() == 0
                && s.max_anisotropy == 1
                && s.comparison == 1
                && s.border == 0
                && s.min_lod.to_bits() == 0
                && s.max_lod.to_bits() == 1094713344
        })
        && t.slot_views.as_slice() == &views[..if color { 5 } else { 2 }]
        && t.constant_reads.as_slice() == &constants[..if color { 2 } else { 1 }]
}

fn sources(t: &Translated, producer: bool, which: Plane) -> Option<Plan> {
    if t.replaced
        || t.stores
        || t.stores_images
        || t.stores_by_address
        || t.used.len()
            != if producer {
                13
            } else if which == Plane::Color {
                24
            } else {
                9
            }
    {
        return None;
    }
    let mut plan = Plan::of(t);
    let n = if !producer && which == Plane::Color {
        3
    } else {
        2
    };
    if !plan.lists
        || plan.memory
        || plan.structures
        || plan.biased != [0; 4]
        || plan.tables.len() != n
        || plan.tables.iter().enumerate().any(|(i, v)| {
            usize::from(v.slot) != i
                || !v.indexed.is_empty()
                || !v.halves.is_empty()
                || v.used.is_empty()
        })
    {
        return None;
    }
    // A bounded descriptor even where regular reads could use a whole-heap byte offset.
    // This is a private bind plan only; the stored shader and normal plans are unmodified.
    for table in &mut plan.tables {
        table.every_slot = true;
    }
    Some(plan)
}

fn root_table(
    range: &D3D12_DESCRIPTOR_RANGE1,
    visibility: D3D12_SHADER_VISIBILITY,
) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: 1,
                pDescriptorRanges: range,
            },
        },
        ShaderVisibility: visibility,
    }
}

fn one(slot: u8, writes: bool) -> D3D12_DESCRIPTOR_RANGE1 {
    D3D12_DESCRIPTOR_RANGE1 {
        RangeType: if writes {
            D3D12_DESCRIPTOR_RANGE_TYPE_UAV
        } else {
            D3D12_DESCRIPTOR_RANGE_TYPE_SRV
        },
        NumDescriptors: 1,
        BaseShaderRegister: u32::from(slot),
        RegisterSpace: ROOT_CBV_SPACE,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
            | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
        OffsetInDescriptorsFromTableStart: 0,
    }
}

fn signature(device: &ID3D12Device, t: &HostShader, compute: bool) -> Option<ID3D12RootSignature> {
    let visibility = if compute {
        D3D12_SHADER_VISIBILITY_ALL
    } else {
        D3D12_SHADER_VISIBILITY_PIXEL
    };
    let words = t.user_data_dwords();
    let tables = one(SLOT_TABLES, false);
    let t3 = one(3, false);
    let exchange = one(RELAY, compute);
    let mut params = vec![
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: USER_DATA_SPACE,
                    Num32BitValues: words,
                },
            },
            ShaderVisibility: visibility,
        },
        root_table(&tables, visibility),
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            ShaderVisibility: visibility,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: u32::from(SLOT_SHIFTS),
                    RegisterSpace: ROOT_CBV_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
        },
    ];
    if compute {
        params.push(root_table(&t3, visibility));
    }
    params.push(root_table(
        &exchange,
        if compute {
            visibility
        } else {
            D3D12_SHADER_VISIBILITY_VERTEX
        },
    ));
    let mut samplers = Vec::new();
    for (n, s) in t.static_samplers.iter().enumerate() {
        samplers.push(D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER(s.filter as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
            MipLODBias: s.mip_lod_bias,
            MaxAnisotropy: s.max_anisotropy,
            ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
            BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
            MinLOD: s.min_lod,
            MaxLOD: s.max_lod,
            ShaderRegister: n as u32,
            RegisterSpace: SAMPLER_SPACE,
            ShaderVisibility: visibility,
        });
    }
    root_signature(device, &params, &samplers, compute, D3D12_ROOT_SIGNATURE_FLAG_NONE)
        .ok()
        .map(|r| r.0)
}

fn bytecode(b: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: b.as_ptr().cast(),
        BytecodeLength: b.len(),
    }
}

impl RetBHost {
    pub(crate) fn new(key: &str, shaders: &[Arc<Shader>], g: &GraphicsState) -> Option<Self> {
        if shaders.len() != 2
            || !g.inputs.is_empty()
            || g.depth_bounds
            || g.samples.Count != 1
            || g.samples.Quality != 0
            || g.targets.NumRenderTargets != 1
            || g.sample_mask != u32::MAX
            || g.depth_format.0 != 0
            || g.topology != D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
            || g.rasterizer.CullMode != D3D12_CULL_MODE_BACK
            || !g.rasterizer.FrontCounterClockwise.as_bool()
            || g.rasterizer.ConservativeRaster != D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF
            || g.rasterizer.FillMode != D3D12_FILL_MODE_SOLID
            || g.rasterizer.ForcedSampleCount != 0
        {
            return None;
        }
        let ms = shaders.iter().find(|s| s.stage == "mesh")?;
        let ps = shaders.iter().find(|s| s.stage == "pixel")?;
        let which = plane(key, blake3::hash(&ps.container).to_hex().as_str())?;
        if blake3::hash(&ms.container).to_hex().as_str() != MESH
            || ms.hash != MESH[..16]
            || ps.hash
                != if which == Plane::Color {
                    &COLOR[..16]
                } else {
                    &MASK[..16]
                }
        {
            return None;
        }
        let h = host()?;
        if !h.is_amd() || !h.is_rdna4() || crate::host::on_wine() {
            return None;
        }
        // Never request ms.translated(), and never feed the omitted MS to the graphics API.
        // Use unpromoted_translated so RET-B's pinned PS ABI is preserved under LARP_PROMOTE_BINDINGS.
        let pixel = ps.unpromoted_translated(false)?;
        if !layout(&pixel.host, false, which) {
            tracing::warn!(?which, "RET-B: pixel signature metadata mismatch");
            return None;
        }
        let pixel_plan = sources(pixel, false, which).or_else(|| {
            tracing::warn!(?which, "RET-B: pixel binding plan refused");
            None
        })?;
        let (mut generated, vs) = larp_shader::emit::translate_reticle_b(&ms.container)
            .map_err(|e| tracing::warn!(?which, error = %e, "RET-B: alternate producer failed"))
            .ok()?;
        if !layout(&generated, true, which) || !vs.starts_with(b"DXBC") || vs.len() < 32 {
            tracing::warn!(?which, "RET-B: producer binding metadata mismatch");
            return None;
        }
        // A generated slot, not a title UAV. It has a separate one-view table.
        if generated.root_uavs.pop() != Some(RELAY) || !generated.root_uavs.is_empty() {
            return None;
        }
        let c = Container::parse(&ms.container).ok()?;
        let programs = larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
        let producer = crate::pipeline::native_half(generated, programs);
        let producer_plan = sources(&producer, true, which).or_else(|| {
            tracing::warn!(?which, "RET-B: producer inputs refused");
            None
        })?;
        let cs_root = signature(&h.device, &producer.host, true)?;
        let gfx_root = signature(&h.device, &pixel.host, false)?;
        let cs_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: both descriptors borrow live COM roots without taking ownership.
            pRootSignature: unsafe { std::mem::transmute_copy(&cs_root) },
            CS: bytecode(&producer.host.dxil),
            ..Default::default()
        };
        let gfx_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: gfx_root outlives this immediate call; the field is ManuallyDrop.
            pRootSignature: unsafe { std::mem::transmute_copy(&gfx_root) },
            VS: bytecode(&vs),
            PS: bytecode(&pixel.host.dxil),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // SAFETY: the two generated programs and unchanged PS are alive for both calls.
        // No disk/driver-blob alias: CachedPSO is empty and no regular manifest is touched.
        let cs: ID3D12PipelineState = unsafe { h.device.CreateComputePipelineState(&cs_desc) }
            .map_err(|e| tracing::warn!(?which, error = %e, "RET-B: private compute PSO refused"))
            .ok()?;
        let gfx: ID3D12PipelineState = unsafe { h.device.CreateGraphicsPipelineState(&gfx_desc) }
            .map_err(|e| tracing::warn!(?which, error = %e, "RET-B: private graphics PSO refused"))
            .ok()?;
        Some(Self {
            plane: which,
            cs,
            cs_root,
            gfx,
            gfx_root,
            producer,
            producer_plan,
            pixel: ps.clone(),
            pixel_plan,
            depth_format: g.depth_format,
            color_format: g.targets.RTFormats[0],
        })
    }
}
