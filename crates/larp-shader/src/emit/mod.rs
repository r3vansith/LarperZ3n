//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A view
//!   table (CBV/SRV/UAV) is the byte offset of its list in
//!   `t<`[`SLOT_TABLES`]`>` times 8 (below); a sampler table is the byte
//!   offset of its first descriptor in its heap, the descriptor index times
//!   16 (the console's descriptor size). The code adds offsets in the
//!   console's units (32 bytes a view descriptor, 16 a sampler). The heap
//!   bases of dynamic resources are 0 and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`. The root signature needs
//!   `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//!   - A view descriptor loaded through a root parameter of type `Table` is
//!     the view at the heap slot the host wrote in dword (address / 32) of
//!     the raw buffer `t<`[`SLOT_TABLES`]`>` in [`ROOT_CBV_SPACE`] (listed
//!     in [`HostShader::root_srvs`]): the stage's lists of host view slots,
//!     one per view table.
//!   - A table's constant view is no descriptor of its own: the dword of
//!     its list says where its constants lie, in the raw view of the title
//!     memory the card reads in place ([`heap_view_slot`], by offset:
//!     [`CONSTANTS_IN_HEAP`]) or at the start of a raw view the host made
//!     for them, and the scalar loads of the console code read raw bytes
//!     there.
//!   - A sampler descriptor through a table, and any descriptor through the
//!     heap itself (root types `ResourceHeap`, `SamplerHeap`: an index the
//!     program computes), is at the index the console address gives: the
//!     host heaps keep the title's order for the title's own slots. A
//!     computed view index is clamped to [`view_title_limit`], the null
//!     slot that ends the title's slots in the host heap.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling: an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch**. The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.

mod abi;
mod alike;
mod bitcode;
/// Typed buffer accesses run on the host GPU (normalized codes, d16 data).
#[cfg(test)]
mod buffer_tests;
pub(crate) mod by_hash;
pub use by_hash::{code_key, rules_for};
pub mod sites;
mod container;
mod counted;
#[cfg(any(feature = "host", all(test, windows)))]
pub mod host;
mod interphigh;
mod lower;
mod made;
mod own_bits;
mod rect;
mod relay;
mod sampler;
mod shader;
mod threading;
pub mod validator;
mod wave;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use interphigh::{InterpHigh, interp_high_half, interp_high_half_setting, summary as interp_high_half_summary};
pub use sampler::StaticSampler;
pub use lower::{
    amd_plain_branches_enabled, bvh_fences_enabled, heap_first_lane_enabled, host_float_bits,
    host_is_amd, host_is_rdna4, host_native_f16_override, host_uses_native_f16, host_uses_wave32,
    mesh_wave32_enabled, parse_host_native_f16_env, promote_bindings_enabled,
    resolve_host_native_f16, root_budget_guard, set_host_amd, set_host_can_wave64,
    set_host_max_wave, set_host_rdna, set_host_rdna4, set_host_uses_native_f16,
    with_promote_cbvs_disabled,
};
pub use rect::rect_list_gs;
pub use shader::{
    BYTES_IN_HEAP, CONSTANTS_IN_HEAP, CONSTANTS_REACH, MEMORY_FAULTS, MEMORY_PAGES,
    PROMOTED_CBV_BASE, PROMOTED_SRV_BASE, PROMOTED_TABLE_SRV_SPACE, ROOT_CBV_SPACE,
    SAMPLER_SPACE, SHIFT_PACK_SHIFT, SLOT_FAULTS, SLOT_MEMORY, SHIFT_STRUCTURE, SLOT_SHIFTS,
    SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_TABLES, TABLE_SLOT_MASK, USER_DATA_SPACE,
    USER_GROUP_BASE, USER_MEMORY_BASE, USER_PROMOTED_SRV_SHIFTS, USER_QUAD_MASK,
    USER_VIEW_ADDRESS, USER_VIEW_BIAS, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS,
    heap_view_slot, set_view_heap_limit, set_view_title_limit, view_heap_limit, view_title_limit,
};
pub use shader::{LOOP_REPORT_ENTRIES, loop_report_read, loop_report_slot};

/// Bit flags for [`rdna_float`] (`LARP_RDNA_FLOAT`, ported from `vodka-amd` `efff93ceb`).
pub mod rdna {
    /// `v_max_f32` / `v_min_f32`: host FMax/FMin without signed-zero normalization.
    pub const MAX_MIN: u32 = 1;
    /// `v_mul_legacy_f32`: plain product when finite/non-zero, or single compare when one factor can be 0/NaN/Inf.
    pub const LEGACY: u32 = 2;
    /// `v_med3_f32` between two ordered constants: minimum of maximum.
    pub const MED3: u32 = 4;
    /// `v_fract_f32`: host Frc as-is (RDNA native `v_fract_f32` never reaches 1.0).
    pub const FRACT: u32 = 8;
    /// All RDNA float forms enabled.
    pub const ALL: u32 = 15;
}

/// On an AMD RDNA host ([`set_host_rdna`]): which console float instructions are emitted as
/// single RDNA-native host operations (`LARP_RDNA_FLOAT`, bitmask of [`rdna`]; all on by
/// default on RDNA hosts, `0` on non-RDNA hosts).
pub fn rdna_float() -> u32 {
    static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| {
        let Some(raw) = std::env::var("LARP_RDNA_FLOAT").ok() else {
            return rdna::ALL;
        };
        let s = raw.trim();
        if s.eq_ignore_ascii_case("off") || s == "0" {
            return 0;
        }
        if s.eq_ignore_ascii_case("all") || s.eq_ignore_ascii_case("on") {
            return rdna::ALL;
        }
        let parsed = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => s.parse::<u32>().ok(),
        };
        parsed.map_or(rdna::ALL, |v| v & rdna::ALL)
    })
}

/// The bits of [`rdna_float`] active on this host (`0` on non-RDNA hosts): for the shader cache key.
pub fn host_rdna_float() -> u32 {
    lower::host_rdna()
}

/// The loop limit without an override: 2^20.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `LARP_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass still runs for seconds (2^20 times a
/// 4K screen is about 10^13 iterations); a much lower limit shows whether
/// such loops are what makes a frame slow. The value is part of the
/// translation, so the shader cache must key on it (`larp-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("LARP_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// Whether a lane stopped by the iteration limit ([`loop_limit`]) says so:
/// with the `diagnostics` feature and `LARP_LOOP_REPORT` set (not `0`),
/// the back edge that stops it stores the program's hash and the loop
/// header's console offset into the host's report buffer
/// ([`loop_report_slot`], `shader::Shader::report_loop`), and the host says
/// each loop once (`larp-gpu`'s `loopreport`). So one run names every
/// program whose loop ends at the limit and not by its own test: a
/// translation that does not end (a value two host waves do not share), or
/// a count read from data the host has not got. The store changes the
/// translation, so the switch is part of the shader cache's key
/// ([`crate::SWITCHES`]); a pixel program with it writes a view, which the
/// card may run without early depth tests.
pub fn loop_report() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("LARP_LOOP_REPORT").is_some_and(|v| v != "0")
    })
}

/// Whether this process runs under Wine (ntdll exports `wine_get_version`), as `larp-gpu`'s
/// `host::on_wine` tells: the default of the translator switches measured on Windows only.
fn on_wine() -> bool {
    static WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WINE.get_or_init(|| {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            // SAFETY: plain lookups in ntdll, always loaded.
            unsafe {
                let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
            }
        }
        #[cfg(not(windows))]
        {
            false
        }
    })
}

/// A translator switch that is on by default on Windows and off under Wine (vkd3d-proton):
/// `1` turns it on, `0` off, anything else (or unset) leaves the default.
fn windows_switch(name: &str) -> bool {
    match std::env::var(name).ok().as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => !on_wine(),
    }
}

/// `LARP_LOOP_EXIT`: a loop whose back edge is a block of its own (a latch reached from one
/// branch whose other side leaves the loop) meets its iteration limit ([`loop_limit`]) in that
/// branch and leaves through the loop's own exit, as a loop whose branch goes straight back
/// already does, instead of returning from the program at the latch. That return inside each
/// loop made AMD's compiler keep the values of the whole program live through its loops
/// (CS_Gather_Classified_19: 256 VGPRs and spills, 144 without). A lane stopped by the limit
/// then goes on after the loop (a pixel lane is no longer discarded there). On by default on
/// Windows (measured on an RX 7900 XT), off under Wine (never measured under vkd3d-proton);
/// `0` / `1` say otherwise. Part of the translation: the shader cache keys on it
/// ([`crate::SWITCHES`], and its value as this host takes it). Ported from cool_fox 6becc5fc2.
pub fn loop_exit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| windows_switch("LARP_LOOP_EXIT"))
}

/// `LARP_JOIN_EDGES`: empty edge blocks are left out of the module
/// ([`bitcode::Module::skip_empty_edges`]), so that a loop whose exits all lead to one join
/// has one exit block, as DXC's code has, not one empty block per exit, which the AMD
/// compiler joined behind per-lane flags (CS 8cb27ccf 144 -> 72 VGPRs, 57724872 96 -> 45).
/// Exact: no instruction moves. On by default on Windows (measured on an RX 7900 XT), off
/// under Wine (never measured under vkd3d-proton); `0` / `1` say otherwise. Part of the
/// translation: the shader cache keys on it ([`crate::SWITCHES`], and its value as this host
/// takes it). Ported from cool_fox 1e316adbe.
pub fn join_edges() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| windows_switch("LARP_JOIN_EDGES"))
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`w32_barrier_opt`].
    pub(crate) static TEST_W32_BARRIER_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn parse_bool_env(name: &str) -> Option<bool> {
    let raw = std::env::var(name).ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => Some(false),
        "1" | "true" | "on" | "yes" => Some(true),
        _ => None,
    }
}

pub(crate) fn on_by_default(v: Option<&str>) -> bool {
    !v.map(str::trim)
        .is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
}

/// `LARP_W32_BARRIER_OPT` (default ON; `0`/`off`/`false`/`no` disables):
/// Wave32 lowering-level LDS synchronization coalescing and hardened `lane_uniform`
/// first-lane read elision (ported from upstream larp PR #772, GPL-3.0-or-later).
pub fn w32_barrier_opt() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_W32_BARRIER_OPT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env("LARP_W32_BARRIER_OPT").unwrap_or(true))
}

#[cfg(test)]
thread_local! {
    /// For tests on this thread: [`smem_vec`].
    pub(crate) static TEST_SMEM_VEC: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_SMEM_VEC` (default ON; `0`/`off`/`false`/`no` disables): multi-dword
/// `s_buffer_load_dwordx2/x4/x8/x16` vectorized into 4-dword `rawBufferLoad.f32` chunks
/// (ported from DropItLikeItsHot 1.4.1).
pub fn smem_vec() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_SMEM_VEC.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env("LARP_SMEM_VEC").unwrap_or(true))
}

/// `LARP_SHADER_D2` (default ON; `0`/`off`/`false`/`no` disables): title-neutral D2
/// lifting passes (`d2.rs`: barrier refinement, LDS range proofs, wave64 split-wave
/// uniform folding, descriptor/address hoisting & adjacent SRV merging, memfence
/// coalescing; ported from DropItLikeItsHot 1.4.1 / Atlas C47/C64/C65B).
pub fn shader_d2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env("LARP_SHADER_D2").unwrap_or(true))
}

/// `LARP_VODKA_PASSES` (default ON; `0`/`off`/`false`/`no` disables): AMD-safe subset
/// of vodka/dlih DXIL clean-up passes (`simplify_select_trees`, `merge_linear_blocks`,
/// `narrow_raw_loads`, `dedup_barriers`; excludes `WAVE_UNIFORM`).
pub fn vodka_passes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env("LARP_VODKA_PASSES").unwrap_or(true))
}

/// `LARP_GFX_REG_OPT` (default ON; `0`/`off`/`false`/`no` disables): sinks pixel-shader
/// `dx.op.loadInput.*` reads down to the nearest common dominator of their uses
/// (ported from Whiskey v0.1.2) to reduce live interpolator VGPR pressure.
pub fn gfx_reg_opt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env("LARP_GFX_REG_OPT").unwrap_or(true))
}

pub use bitcode::opt::guarded::{
    lighting_gates_enabled, loop_lighting_gates_enabled, pixel_wave_skip_enabled,
    wave_fast_skip_enabled,
};

/// `LARP_SELECTIVE_SKIPS` (default OFF; `1`/`on`/`true`/`yes` enables; ported from
/// `ravana` `955c9ae95` to prevent RT foliage/water light flashing across 156 compute shaders):
/// Strips only the `s_cbranch_execz` skips enclosing offsets that blocked lowering,
/// leaving unrelated per-lane skips intact so inactive waves skip dead work.
pub fn selective_skips_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env("LARP_SELECTIVE_SKIPS").unwrap_or(false))
}

/// `LARP_LANE_LOOPS` (default ON; `0`/`off`/`false`/`no` disables; ported from `ravana`
/// `64bf5cda1`/`a4bb1436f`): counts the closing block of a loop each lane leaves on its
/// own as non-all-lane so two 32-lane host waves never meet or swap stale values there.
pub fn lane_loops_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env("LARP_LANE_LOOPS").unwrap_or(true))
}

/// `LARP_LDS_WAVE_FENCE` (default ON; `0`/`off`/`false`/`no` disables; ported from `ravana`
/// `b39e2c89a`): inserts a group-shared memory fence (`dx.op.barrier(8)`, no thread wait)
/// before ordered LDS accesses in compute shaders whose console wave runs as one host wave.
pub fn lds_wave_fence_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env("LARP_LDS_WAVE_FENCE").unwrap_or(true))
}

/// `LARP_COUNTER_TURNS` (default ON; `0`/`off`/`false`/`no` disables; ported from `ravana`
/// `d63ebc55f`): serializes the two 32-lane halves of a single-wave group at LDS atomic
/// counters (`ds_add_rtn_u32` / `ds_sub_rtn_u32`) when a shader uses 2+ counters.
pub fn counter_turns_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env("LARP_COUNTER_TURNS").unwrap_or(true))
}

/// `LARP_SHADER_NONUNIFORM_HELPER` (default ON; `0`/`off`/`false`/`no` disables; ported from
/// `darner` `f5456b632` / PR #1118): marks pixel-shader heap handles whose descriptor address
/// derives from a first-lane read that helper lanes keep their own value of as
/// `NonUniformResourceIndex` so AMD compilers do not scalarise them to a single lane.
pub fn nonuniform_helper_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env("LARP_SHADER_NONUNIFORM_HELPER").unwrap_or(true))
}

/// Pass bit in [`shader_opt`] enabling LLVM/DXIL Fast-FP flags and non-strict `FMad`
/// contraction (bit 10, cleanly above `bitcode::opt::ALL = 1023`).
pub(crate) const FAST_FP: u32 = 1024;

/// LLVM 3.7 FastMathFlags: `UnsafeAlgebra | nsz | arcp` (`0x19`), keeping `nnan`/`ninf`
/// off so AMD `amdxc64.dll` preserves NaN/Inf guards in indirect lighting.
pub const FAST_FP_SAFE: u8 = 0x19;

/// LLVM 3.7 FastMathFlags: full `fast` (`0x1f`: `UnsafeAlgebra | nnan | ninf | nsz | arcp`).
pub const FAST_FP_FULL: u8 = 0x1f;

/// Effective LLVM FastMathFlags byte for non-strict float binary ops on this host:
/// - `LARP_AMD_FAST_FP=0` / `off` / `strict` -> `0` (strict IEEE on any host)
/// - `LARP_AMD_FAST_FP=1` / `full` -> `0x1f` (full fast-math on any host)
/// - `LARP_AMD_FAST_FP=safe` / `0x19` -> `0x19` (NaN/Inf-safe fast-math)
/// - unset: `0x19` on AMD (safe FMA + `arcp` + reassociation without breaking NaN/Inf
///   guards), `0x1f` on non-AMD hosts.
///
/// Read dynamically against `lower::host_is_amd()` so the shader cache key and translation
/// agree once the host GPU vendor is detected.
pub fn fast_fp_flags() -> u8 {
    static OVERRIDE: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        parse_fast_fp_override(std::env::var("LARP_AMD_FAST_FP").ok().as_deref())
    });
    fast_fp_flags_for(lower::host_is_amd(), ov)
}

fn parse_fast_fp_override(value: Option<&str>) -> Option<u8> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "strict") => Some(0),
        Some("1" | "on" | "true" | "full" | "0x1f") => Some(FAST_FP_FULL),
        Some("safe" | "0x19") => Some(FAST_FP_SAFE),
        _ => None,
    }
}

fn fast_fp_flags_for(is_amd: bool, ov: Option<u8>) -> u8 {
    ov.unwrap_or(if is_amd { FAST_FP_SAFE } else { FAST_FP_FULL })
}

/// The clean-up passes that run over a translated program before it is
/// written (`bitcode::opt`): a set of that module's pass bits. Every pass
/// is exact, so the switch is for telling a translator fault from a
/// clean-up fault, and for measuring what the clean-up is worth.
/// `LARP_SHADER_OPT`:
/// - unset: every pass (`bitcode::opt::ALL | FAST_FP`).
/// - `0`: none (the module as the lowering made it).
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one).
///   64 one read for one place of a buffer the program cannot change,
///   over the blocks above it. 128 hoist handles, 256 LICM, 512 guarded
///   demand, 1024 Fast-FP (`FAST_FP`), 2048 position-free value placement
///   in compute shaders (`VALUES`). Default `4095` enables every pass.
///
/// Part of the translation: the shader cache keys on it (`larp-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| parse_shader_opt(std::env::var("LARP_SHADER_OPT").ok().as_deref()))
}

/// Whether pixel-shader discard calls are deferred to a unified exit block.
/// This is an opt-in workaround for an AMD RDNA 2 DXIL compiler miscompile;
/// it leaves translations unchanged unless LARP_DEFER_DISCARDS=1.
pub fn defer_pixel_discards() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LARP_DEFER_DISCARDS").is_ok_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on"
            )
        })
    })
}

/// `LARP_SHADER_OPT`'s value; every pass when it is unset or
/// unreadable.
fn parse_shader_opt(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    let all = bitcode::opt::ALL | FAST_FP;
    parsed.map_or(all, |n| n & all)
}

/// `LARP_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// The digest D3D12 checks in a DXBC container's header (bytes 4..20): the
/// hash of the container's bytes from 20 on, as translations carry it
/// (`container::hash`). For containers made elsewhere (shader replacement).
pub fn container_digest(container: &[u8]) -> [u8; 16] {
    container::hash(container.get(20..).unwrap_or_default())
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// Table descriptors (root parameter, dword in the table), in order,
    /// whose buffer the shader moves sixteen bits a channel through as
    /// unsigned integers, through an unsigned handle: every access through
    /// the place is a d16
    /// typed access (`buffer_load_format_d16_*`, `buffer_store_format_d16_*`)
    /// or a format load whose result the code reads only as halves, and the
    /// program picks nothing from that table at run time. On the console
    /// those 16 bits move as they are through a 16-bit integer view (the
    /// title's `R16G16B16A16_UINT` and `R16_UINT` buffers) and a 16-bit
    /// float one alike; an unsigned view carries them unchanged, and the
    /// host shows a 16-bit float or signed buffer view at these places as
    /// the unsigned format of the same layout.
    pub half_views: Vec<(u8, u32)>,
    /// The accesses lowered so, for the log.
    pub half_accesses: u32,
    /// A console wave64 compute program run as two host waves of 32 that meet at a group
    /// barrier around its LDS accesses (`lower::Lower::split_lds`): the meetings made, and
    /// those left out where no LDS write can lie since the halves last met
    /// (`lower::lds_left_out`). Zero for every other program.
    pub lds_meetings: [u32; 2],
    /// The tables' constant views the program reads, each one it loads from
    /// a fixed place in a table ([`SLOT_TABLES`]): root parameter, dword of
    /// the view in its table, the end of the bytes it reads there at
    /// offsets fixed in its code, and the number of its reads at offsets
    /// the code computes. For the host's diagnostics: the reads past a
    /// view's size.
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    /// The table entries (root parameter, entry) whose dword the program
    /// takes as a view's heap slot alone: it reads the view's descriptor as
    /// numbers (its size), or reads or writes the view through a handle that
    /// is no raw shader view's. With
    /// [`EVERY_ENTRY`] for the entry: any entry of the table (it reaches
    /// the table for such a use at a place its code does not fix). At
    /// every other entry the host may name a buffer view's bytes where they
    /// lie in place of a view ([`BYTES_IN_HEAP`]): the program makes only
    /// raw handles of it, which take the dword either way, or none.
    pub slot_views: Vec<(u8, u32)>,
    /// Static table-bound constant buffers promoted to native root CBVs
    /// (`b<b_reg>` in [`ROOT_CBV_SPACE`]): `(b_reg, table_root_slot, table_entry_index)`.
    pub promoted_cbvs: Vec<(u8, u8, u32)>,
    /// Static read-only constant-offset table buffer SRVs promoted to native root
    /// SRVs (`t<t_reg>` in [`ROOT_CBV_SPACE`]):
    /// `(t_reg, table_root_slot, table_entry_index, max_bytes)`.
    pub promoted_srvs: Vec<(u8, u8, u32, u32)>,
    /// Static read-only table SRVs (dynamic-offset raw buffers and textures/typed buffers)
    /// promoted to 1-DWORD native root descriptor tables (`t<t_reg>` in
    /// [`PROMOTED_TABLE_SRV_SPACE`]):
    /// `(t_reg, table_root_slot, table_entry_index, dxil_shape)` where `dxil_shape` is
    /// `1,2,4,5,6,7,10,11` with bit `0x80` set for unsigned-integer typed views.
    pub promoted_table_srvs: Vec<(u8, u8, u32, u8)>,
    /// How many of [`Self::promoted_table_srvs`], counted from its end, share
    /// one root descriptor table (a *bundle*, `LARP_BUNDLE_TABLE_SRVS`).
    pub promoted_bundle: u8,
    /// Sampler tables bound as root descriptor tables (`s<s_reg>..` in
    /// [`PROMOTED_TABLE_SRV_SPACE`], `LARP_PROMOTE_SAMPLERS`):
    /// `(first_s_reg, table_root_slot, first_entry, count)`.
    pub promoted_samplers: Vec<(u8, u8, u32, u8)>,
    /// Static table UAVs promoted to a 1-DWORD root descriptor table
    /// (`u<u_reg>` in [`PROMOTED_TABLE_SRV_SPACE`], `LARP_PROMOTE_TABLE_UAVS`):
    /// `(u_reg, table_root_slot, table_entry_index, dxil_shape)`.
    pub promoted_table_uavs: Vec<(u8, u8, u32, u8)>,
    /// Number of planned raw table SRVs (`t0..t(base-1)`) ahead of any promoted
    /// raw table UAVs in `USER_PROMOTED_SRV_SHIFTS`.
    pub raw_uav_shift_base: u8,
    /// True when non-heap [`SLOT_TABLES`] words pack `(shift >> 2)` in bits
    /// `28..29` (`SHIFT_PACK_SHIFT`).
    pub packed_shifts: bool,
}

/// The entry of [`HostShader::slot_views`] that stands for every entry of
/// its table.
pub const EVERY_ENTRY: u32 = u32::MAX;

/// The most DWORDs a D3D12 root signature holds.
pub const ROOT_SIGNATURE_DWORDS: u32 = 64;

/// The most root-signature DWORDs one stage's parameters may take while it
/// carries promoted bindings (`LARP_ROOT_BUDGET_GUARD`).
pub fn stage_root_cap(stage: HwStage) -> u32 {
    match stage {
        HwStage::Cs => ROOT_SIGNATURE_DWORDS,
        HwStage::Ps => 36,
        _ => 28,
    }
}

/// The root-signature DWORDs of one stage's parameters as `larp-gpu`
/// declares them (`pipeline/host.rs`).
pub fn root_dwords_of(user_dwords: u32, root_cbvs: &[u8], root_srvs: &[u8], root_uavs: &[u8], tables: u32) -> u32 {
    let srvs: u32 = root_srvs.iter().map(|&s| if s == SLOT_TABLES { 1 } else { 2 }).sum();
    let uavs: u32 = root_uavs.iter().map(|&s| if s < 64 { 1 } else { 2 }).sum();
    user_dwords + 2 * root_cbvs.len() as u32 + srvs + uavs + tables
}

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }

    /// The root-signature DWORDs this stage's parameters take ([`root_dwords_of`]).
    pub fn root_dwords(&self) -> u32 {
        root_dwords_of(
            self.user_data_dwords(),
            &self.root_cbvs,
            &self.root_srvs,
            &self.root_uavs,
            promoted_tables_of(
                self.promoted_table_srvs.len(),
                self.promoted_bundle,
                self.promoted_samplers.len(),
                self.promoted_table_uavs.len(),
            ),
        )
    }

    /// The entries of [`Self::promoted_table_srvs`] that have a root
    /// descriptor table each, and those of the bundle ([`Self::promoted_bundle`]).
    pub fn table_srv_split(&self) -> (&[(u8, u8, u32, u8)], &[(u8, u8, u32, u8)]) {
        let n = self.promoted_table_srvs.len();
        let bundled = bundle_len(n, self.promoted_bundle);
        self.promoted_table_srvs.split_at(n - bundled)
    }

    /// The bundle's range: its first register and its descriptor count.
    pub fn bundle_range(&self) -> Option<(u8, u8)> {
        let (_, bundled) = self.table_srv_split();
        let (first, last) = (bundled.first()?.0, bundled.last()?.0);
        Some((first, last.checked_sub(first)?.checked_add(1)?))
    }

    /// Whether any binding of the stage was promoted out of its tables.
    pub fn has_promotions(&self) -> bool {
        !(self.promoted_cbvs.is_empty()
            && self.promoted_srvs.is_empty()
            && self.promoted_table_srvs.is_empty()
            && self.promoted_samplers.is_empty()
            && self.promoted_table_uavs.is_empty())
    }
}

/// How many of `n` promoted table SRVs a bundle of `bundle` holds.
pub fn bundle_len(n: usize, bundle: u8) -> usize {
    let b = usize::from(bundle).min(n);
    if b >= 2 { b } else { 0 }
}

/// The root descriptor tables the promoted bindings take, a DWORD each.
pub fn promoted_tables_of(table_srvs: usize, bundle: u8, samplers: usize, table_uavs: usize) -> u32 {
    let bundled = bundle_len(table_srvs, bundle);
    (table_srvs - bundled + usize::from(bundled != 0) + samplers + usize::from(table_uavs != 0)) as u32
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    // An AMD host translated for 32 lanes: the programs listed run as native waves of 64
    // ([`lower::native_wave64_programs`]); as the others if that form does not translate.
    if host_uses_wave32() {
        let listed = Container::parse(container)
            .map(|c| lower::native_wave64_programs().contains(&by_hash::hash(&c)))
            .unwrap_or(false);
        if listed {
            if let Ok(shader) = lower::with_forced_wave64(|| translate_for_host(container)) {
                return Ok(shader);
            }
        }
    }
    let first = translate_for_host(container);
    // A host whose widest waves are 64 lanes (AMD RDNA) runs waves of 32 too: a program
    // that does not translate for 64 lanes is translated once more with the forms for 32
    // lanes, the ones tested on NVIDIA. Every program that translates stays as it was.
    if matches!(first, Err(ShaderError::Unsupported { .. })) && lower::host_runs_wave64() && !host_uses_wave32() {
        if let Ok(shader) = lower::with_forced_wave32(|| translate_for_host(container)) {
            return Ok(shader);
        }
    }
    first
}

/// [`translate`] with the forms of the host's wave size (or those [`lower::with_forced_wave32`]
/// asks for).
fn translate_for_host(container: &[u8]) -> Result<HostShader, ShaderError> {
    let _zone = larp_tracy::zone!("shader: translate");
    let c = Container::parse(container)?;
    let native = translated_program(&c)?;
    let p = crate::spill::build(&native)?;
    // Host ray queries in place of listed structure walks ([`sites`]); as before if that
    // form does not translate.
    if let Some(q) = sites::substituted(&c, &native, &p) {
        match translate_built(&c, &native, &q) {
            Ok(shader) => return Ok(shader),
            Err(e) => sites::note(by_hash::hash(&c), &format!("translated with its walks: {e}")),
        }
    }
    translate_built(&c, &native, &p)
}

/// [`translate`] of a pixel program's container, as the variant that takes the
/// quad sample mask: the program begins by killing every pixel whose bit of the
/// [`USER_QUAD_MASK`] dword is clear, and is depth-tested after it runs
/// (`lower::with_quad_mask`). Programs of other stages translate as by [`translate`].
pub fn translate_quad_masked(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_quad_mask(|| translate(container))
}

/// The pixel stage of the quad mask variant of a pipeline that has none (depth or
/// stencil only): it reads the position the first stage writes (`first`, its
/// translation's container, at the same row of its signature), kills the pixels
/// whose bit of the [`USER_QUAD_MASK`] dword is clear and writes no target.
pub fn quad_mask_ps(first: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(first)?;
    let outputs = match c.part(FourCC::OSG1) {
        Some(part) => signature(part.data)?,
        None => Vec::new(),
    };
    let mut position = outputs
        .into_iter()
        .find(|e| e.kind == 3)
        .ok_or(ShaderError::Malformed("a first stage that writes no position"))?;
    position.interp = 4;
    position.usage = 0;
    let mut s = shader::Shader::new(true);
    s.inputs = vec![position];
    let b = s.entry;
    let h = s.user_data_handle();
    s.user_data = 1;
    let row = s.m.i32(0);
    let r = s.op(b, "cbufferLoadLegacy.i32", bitcode::Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row]);
    let mask = s.m.extract(b, r, 0);
    s.kill_by_quad_mask(b, 0, mask);
    s.m.terminate(b, bitcode::Term::Ret);
    Ok(HostShader {
        stage: HwStage::Ps,
        dxil: s.finish(),
        user_data: vec![UserData { index: 0, slot: 0, root: RootType::Other(USER_QUAD_MASK), dword: 0 }],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        promoted_cbvs: Vec::new(),
        promoted_srvs: Vec::new(),
        promoted_table_srvs: Vec::new(),
        promoted_bundle: 0,
        promoted_samplers: Vec::new(),
        promoted_table_uavs: Vec::new(),
        raw_uav_shift_base: 0,
        packed_shifts: false,
        lds_meetings: [0; 2],
    })
}

/// The program of `c` that [`translate`] translates: its vertex, pixel, compute or mesh
/// program.
fn translated_program(c: &Container) -> Result<NativeProgram, ShaderError> {
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })
}

/// Whether [`translate`] of `container` can differ between builds with and without the
/// `diagnostics` feature: in a diagnostics build, for a program with a site with a candidate body
/// in [`sites`]' table, which such a build counts ([`sites::counted`], for no other program).
/// The translation reads the feature nowhere else but in [`loop_limit`], whose value is a setting
/// of its own. The shader cache keys on it.
pub fn differs_by_diagnostics(container: &[u8]) -> bool {
    sites::counted() && Container::parse(container).is_ok_and(|c| sites::has_bodies(by_hash::hash(&c)))
}

/// What `LARP_NO_LIVE_QUADS` says of the pixel programs whose killed lanes go on with their
/// quad ([`structure::live_quad_sources`]): which of them are translated with those lanes
/// leaving at the kill instead ([`structure::without_live_quads`]).
///
/// On AMD cards under Windows (RX 6800 XT, RX 6950 XT, RX 6600 and RX 9070 XT in the reports;
/// driver 32.0.21045.29003) a pixel program in the first form removed the device seconds
/// into the world (0x887A0006, a page fault at an address inside no allocation): its kill
/// reads the live bit of the four lanes of the quad (`isHelperLane`, four `QuadReadLaneAt`),
/// and the lanes of a quad without a live lane leave there (`discard`, `ret`). Several
/// programs of that form each did it alone, and with every one in the other form the world
/// ran on (#353: Dyll-Dot found the form and wrote the switch; #430: 88 minutes on the
/// RX 6950 XT). Why the driver faults on it is not known.
///
/// The other form is the one a program falls back to when the first does not translate:
/// a killed lane is no quad partner past the kill, so derivatives at the edge of an
/// alpha-tested surface can differ.
#[derive(Debug, Clone, PartialEq, Eq)]
enum NoLiveQuads {
    /// Not set, or not readable: every such program on an AMD host under Windows, none on another
    /// (nor under Wine, [`live_quads_host`]).
    ByHost,
    /// `0`, `off`, `none`, `false`, `no`.
    None,
    /// `1`, `on`, `all`, `true`, `yes`, also as one entry of a list (`all,<hash>`).
    All,
    /// A list of program hashes (16 hex digits each, `0x` before them allowed, by commas), in order.
    Named(Vec<u64>),
}

/// The words for every program and for none, as `LARP_NO_LIVE_QUADS` takes them (case aside).
const NO_LIVE_QUADS_ALL: [&str; 5] = ["1", "on", "all", "true", "yes"];
const NO_LIVE_QUADS_NONE: [&str; 5] = ["0", "off", "none", "false", "no"];

#[cfg(test)]
fn parse_no_live_quads(value: Option<&str>) -> NoLiveQuads {
    read_no_live_quads(value).0
}

/// [`NoLiveQuads`] of a `LARP_NO_LIVE_QUADS` value, and the entries of a list that are no
/// program hash and no word for every program, as written (for the log, [`no_live_quads_unread`]).
fn read_no_live_quads(value: Option<&str>) -> (NoLiveQuads, Vec<String>) {
    let v = value.map(str::trim).unwrap_or_default();
    let word = v.to_ascii_lowercase();
    if word.is_empty() {
        return (NoLiveQuads::ByHost, Vec::new());
    }
    if NO_LIVE_QUADS_NONE.contains(&word.as_str()) {
        return (NoLiveQuads::None, Vec::new());
    }
    if NO_LIVE_QUADS_ALL.contains(&word.as_str()) {
        return (NoLiveQuads::All, Vec::new());
    }
    let hash = |h: &str| {
        let digits = h.strip_prefix("0x").or_else(|| h.strip_prefix("0X")).unwrap_or(h);
        (digits.len() == 16).then(|| u64::from_str_radix(digits, 16).ok()).flatten()
    };
    let (mut named, mut unread, mut all) = (Vec::new(), Vec::new(), false);
    for entry in v.split(',').map(str::trim).filter(|h| !h.is_empty()) {
        if NO_LIVE_QUADS_ALL.contains(&entry.to_ascii_lowercase().as_str()) {
            all = true;
        } else if let Some(h) = hash(entry) {
            named.push(h);
        } else {
            unread.push(entry.to_owned());
        }
    }
    let asked = if all {
        // Every program: the hashes beside it name some of them.
        NoLiveQuads::All
    } else if named.is_empty() || !unread.is_empty() {
        // An entry that is no hash: as not set, so an AMD host keeps its default.
        NoLiveQuads::ByHost
    } else {
        named.sort_unstable();
        named.dedup();
        NoLiveQuads::Named(named)
    };
    (asked, unread)
}

impl NoLiveQuads {
    /// Whether the pixel program `hash` is translated with its killed lanes leaving at the kill.
    fn takes(&self, host_amd: bool, hash: u64) -> bool {
        match self {
            NoLiveQuads::ByHost => host_amd,
            NoLiveQuads::None => false,
            NoLiveQuads::All => true,
            NoLiveQuads::Named(named) => named.binary_search(&hash).is_ok(),
        }
    }

    /// What the translation cache keys: nothing when no program is taken, so the keys of
    /// the hosts and runs it changes nothing for stay as they were.
    fn key(&self, host_amd: bool) -> Option<String> {
        match self {
            NoLiveQuads::ByHost => host_amd.then(|| "all".to_owned()),
            NoLiveQuads::None => None,
            NoLiveQuads::All => Some("all".to_owned()),
            NoLiveQuads::Named(named) => {
                Some(named.iter().map(|h| format!("{h:016x}")).collect::<Vec<_>>().join(","))
            }
        }
    }
}

fn no_live_quads_read() -> &'static (NoLiveQuads, Vec<String>) {
    static ASKED: std::sync::OnceLock<(NoLiveQuads, Vec<String>)> = std::sync::OnceLock::new();
    ASKED.get_or_init(|| read_no_live_quads(std::env::var("LARP_NO_LIVE_QUADS").ok().as_deref()))
}

fn no_live_quads() -> &'static NoLiveQuads {
    &no_live_quads_read().0
}

/// The entries of `LARP_NO_LIVE_QUADS` that were not read (no program hash, no word for every
/// program), as written: for the log, which this crate does not write.
pub fn no_live_quads_unread() -> &'static [String] {
    &no_live_quads_read().1
}

/// `LARP_NO_LIVE_QUADS` as it comes out on this host ([`NoLiveQuads`]), for the translation
/// cache's key and the log: `all`, a list of hashes, or nothing. The host's vendor is read
/// at each call (`set_host_amd`, when the host device is made), not kept.
pub fn no_live_quads_key() -> Option<String> {
    no_live_quads().key(live_quads_host())
}

/// `LARP_KILLS_GO_ON`: the pixel programs whose killed lanes go on with their quad
/// ([`structure::live_quad_sources`]) that are translated with every lane going on past the
/// kill, the killed ones until the export ([`lower::with_kills_going_on`]). Read as
/// `LARP_NO_LIVE_QUADS` is (`0`, `all`, a list of program hashes); unset, none. It wins over
/// `LARP_NO_LIVE_QUADS` for the programs it takes.
///
/// A third form beside the two of [`NoLiveQuads`]: as the first, a lane that goes on past a
/// kill has its quad partners, so a sample past the kill has its derivatives (with the lanes
/// leaving at the kill, the form an AMD host takes, it has not: the level of detail of a
/// texture sampled past a kill is undefined in the pixels beside a killed one, which shows as
/// coarse blocks around alpha-tested foliage); as the second, no lane reads the live bits of
/// its quad (`isHelperLane`, four `QuadReadLaneAt`) and none leaves at the kill: the two
/// things the first form does where the AMD Windows driver removed the device (#353).
fn kills_go_on() -> &'static NoLiveQuads {
    static ASKED: std::sync::OnceLock<NoLiveQuads> = std::sync::OnceLock::new();
    ASKED.get_or_init(|| read_kills_go_on(std::env::var("LARP_KILLS_GO_ON").ok().as_deref()))
}

/// [`NoLiveQuads`] of a `LARP_KILLS_GO_ON` value: read as `LARP_NO_LIVE_QUADS` is, but with no
/// default by host: unset or not readable, it takes no program on any host.
fn read_kills_go_on(value: Option<&str>) -> NoLiveQuads {
    match read_no_live_quads(value).0 {
        NoLiveQuads::ByHost => NoLiveQuads::None,
        asked => asked,
    }
}

/// `LARP_KILLS_GO_ON` as read, for the log: `all`, a list of hashes, or nothing.
pub fn kills_go_on_key() -> Option<String> {
    kills_go_on().key(false)
}

/// The host [`NoLiveQuads::ByHost`] takes programs on: an AMD card under Windows only. The
/// device losses it avoids were AMD's Windows driver's (`amdxc64`); under Wine the programs go
/// to vkd3d-proton and RADV/ACO, which run the first form, and the other form there gives the
/// quad partners of killed lanes undefined derivatives (rainbow glass and lamps on an RX 9070 XT
/// under Proton). As `LARP_LOOP_EXIT` and `LARP_JOIN_EDGES`, measured on Windows only.
fn live_quads_host() -> bool {
    lower::host_is_amd() && !on_wine()
}

/// [`translate`] with every pixel program's killed lanes leaving at the kill, whatever
/// `LARP_NO_LIVE_QUADS` says: the form [`NoLiveQuads`] picks, for tools and tests.
pub fn translate_leaving_at_kills(container: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let native = translated_program(&c)?;
    let p = crate::spill::build(&native)?;
    FELL_BACK.with(|f| f.set(None));
    structure::without_live_quads(|| translate_structured(&c, &native, &p))
}

/// [`translate`] with every lane of a pixel program going on past its kills, whatever the
/// switches say: the form `LARP_KILLS_GO_ON` picks, for tools and tests.
pub fn translate_going_on_past_kills(container: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let native = translated_program(&c)?;
    let p = crate::spill::build(&native)?;
    FELL_BACK.with(|f| f.set(None));
    lower::with_kills_going_on(|| translate_structured(&c, &native, &p))
}

/// Whether the PCI device id `device` of an AMD (`0x1002`) adapter is an RDNA 4
/// card (RX 9000 discrete): Navi 48 (`0x7550`–`0x755F`) and Navi 44 (`0x7590`–`0x759F`,
/// RX 9060 XT / 9060).
pub fn rdna4_device(device: u32) -> bool {
    matches!(device, 0x7550..=0x755F | 0x7590..=0x759F)
}

/// Pixel programs known to cause `0x887A0006` device removals on AMD Windows
/// drivers (`amdxc64.dll`) unless killed lanes exit immediately
/// (`without_live_quads`): `larp` #353, `larp-amd` #119/#476/#479/#493/#526,
/// and RX 9000 reports (`vodka-rdna` `e48536bc`).
const AMD_UNSAFE_KILLS_GO_ON: [u64; 5] = [
    0x35df_f737_5942_8365,
    0x43fc_2af1_f709_20f1,
    0x59b1_ba49_4f18_c894,
    0xb375_6505_5f2f_7d3b,
    0xc10e_7d95_d826_6d2a,
];

/// Whether pixel program `hash` may use `kills_go_on` (`with_kills_going_on`)
/// under `asked` and `amd_windows` (`live_quads_host()`). Explicit hash lists
/// still override, while `all` excludes [`AMD_UNSAFE_KILLS_GO_ON`] on AMD Windows.
fn kills_go_on_allowed(asked: &NoLiveQuads, amd_windows: bool, hash: u64) -> bool {
    asked.takes(false, hash)
        && !(amd_windows
            && !matches!(asked, NoLiveQuads::Named(_))
            && AMD_UNSAFE_KILLS_GO_ON.binary_search(&hash).is_ok())
}

/// [`translate`] of the program built. A pixel program whose killed lanes go on with their
/// quad ([`structure::live_quad_sources`]) and does not translate so is translated with them
/// leaving at the kill ([`structure::without_live_quads`]), as before they went on; so is
/// one `LARP_NO_LIVE_QUADS` takes ([`NoLiveQuads`]), without the first form being tried.
fn translate_built(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<HostShader, ShaderError> {
    FELL_BACK.with(|f| f.set(None));
    if native.stage != HwStage::Ps {
        // Whole-quad mode is a pixel program's: no other stage has a kill that goes on.
        return structure::without_live_quads(|| translate_structured(c, native, p));
    }
    let hash = by_hash::hash(c);
    if kills_go_on_allowed(kills_go_on(), live_quads_host(), hash) && !structure::live_quad_sources(p).is_empty() {
        // Every lane goes on past the kills; a program that does not translate so leaves at
        // them, as one that does not translate in the first form does.
        return match lower::with_kills_going_on(|| translate_structured(c, native, p)) {
            Err(e) => {
                FELL_BACK.with(|f| f.set(Some(e)));
                structure::without_live_quads(|| translate_structured(c, native, p))
            }
            r => r,
        };
    }
    if no_live_quads().takes(live_quads_host(), by_hash::hash(c)) && !structure::live_quad_sources(p).is_empty() {
        return structure::without_live_quads(|| translate_structured(c, native, p));
    }
    match translate_structured(c, native, p) {
        Err(e) if !structure::live_quad_sources(p).is_empty() => {
            FELL_BACK.with(|f| f.set(Some(e)));
            structure::without_live_quads(|| translate_structured(c, native, p))
        }
        r => r,
    }
}

thread_local! {
    /// Why the last [`translate_built`] on this thread left its killed lanes leaving at the
    /// kill, if it did ([`live_quads_fell_back`]).
    static FELL_BACK: std::cell::Cell<Option<ShaderError>> = const { std::cell::Cell::new(None) };
}

/// Whether the last translation on this thread fell back to killed lanes leaving at the kill,
/// with the error of the attempt that had them go on; taken once.
pub fn live_quads_fell_back() -> Option<ShaderError> {
    FELL_BACK.take()
}

/// The kills of the last emission on this thread ([`emit`]) whose branch a lane takes by its
/// quad ([`structure::live_quad_sources`]): those where a quad with no live lane leaves, and
/// those where every lane goes on (the kill sits where a quad's lanes may be apart).
pub fn live_quads_lowered() -> [u32; 2] {
    lower::take_live_quads()
}

/// The kills of `container`'s pixel program whose killed lanes go on with their quad
/// ([`structure::live_quad_sources`]): mask operations whose result an `s_wqm` reads and whose
/// SCC a branch reads. Zero for any other program, and for one that does not build.
pub fn live_quad_kills(container: &[u8]) -> usize {
    let Ok(c) = Container::parse(container) else { return 0 };
    let Ok(native) = translated_program(&c) else { return 0 };
    if native.stage != HwStage::Ps {
        return 0;
    }
    let Ok(p) = crate::spill::build(&native) else { return 0 };
    let sources = structure::live_quad_sources(&p);
    let read: std::collections::HashSet<_> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.name().starts_with("s_cbranch_scc"))
        .filter_map(|i| i.read(ir::Reg::Scc))
        .collect();
    p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.write(ir::Reg::Scc).is_some_and(|s| read.contains(&s)))
        .filter(|i| i.writes.iter().any(|&(r, v)| matches!(r, ir::Reg::S(_)) && sources.contains(&v)))
        .count()
}

/// The instructions of `container`'s program that read other lanes as the console's lanes:
/// [pixel reads within a quad, compute samples with implicit derivatives, `ds_bpermute_b32` in a
/// compute wave of 64] ([`lower::lane_reads`]). Zeros for a program that does not build.
pub fn lane_reads(container: &[u8]) -> [usize; 3] {
    let Ok(c) = Container::parse(container) else { return [0; 3] };
    let Ok(native) = translated_program(&c) else { return [0; 3] };
    let Ok(p) = crate::spill::build(&native) else { return [0; 3] };
    lower::lane_reads(&p, native.stage, native.wave64)
}

/// [`translate_built`] of one structurisation.
fn translate_structured(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<HostShader, ShaderError> {
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let st = structure::structure(p);
    let res = resource::track(p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(p, native)?;
    let st = st?;
    emit(c, native, p, &st, &io, &res)
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let _zone = larp_tracy::zone!("shader: emit");
    // `LARP_INTERP_HIGH_HALF` (report or 1): the program's f16 interpolations counted once.
    if interphigh::interp_high_half() != interphigh::InterpHigh::Off {
        interphigh::scan(by_hash::hash(c), native.stage, p);
    }
    ir::with_gone(by_hash::stripped_gone(c), || {
        match emit_forms(c, native, p, st, io, res) {
            // A descriptor only measured: once more with eight-dword loads taken for 2D
            // images ([`lower::with_measured_descriptors`]).
            Err(ShaderError::Unsupported { what, .. }) if what == lower::ONLY_DATA => {
                lower::with_measured_descriptors(|| emit_forms(c, native, p, st, io, res))
            }
            r => r,
        }
    })
}

/// [`emit`]: the forms tried.
fn emit_forms(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    // (what an earlier program's lowering on this thread left behind)
    lower::take_needs();
    lower::take_live_quads();
    lower::take_loop_barriers();
    // the rules of this one program, for every form of it tried below
    let _rules = by_hash::enter(by_hash::rules(c));
    let hash = by_hash::hash(c);
    let _hash = by_hash::enter_hash(hash);
    // and its lowering details by its own hash ([`by_hash::Lowering`])
    let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
    let mark = LOOP_BARRIER_FORMS.with_borrow(Vec::len);
    let chosen = forms(c, native, p, st, io, res);
    // A group of one console wave runs as the console runs it, with two console lanes to a host
    // thread ([`lane_pairs`]), when the form chosen kept group barriers in a loop each lane
    // leaves on its own ([`LOOP_BARRIER_FORMS`]). The group is then one host wave, and no
    // barrier waits for another wave; on a host of 32-lane waves, a program whose lane pairs
    // are refused is refused ([`paired_or_refused`]). A form that was tried and dropped does
    // not count.
    let kept = matches!(&chosen, Ok(shader)
        if LOOP_BARRIER_FORMS.with_borrow(|forms| forms[mark..].contains(&shader.dxil)));
    let paired = (kept && one_console_wave(native)).then(|| lane_pairs(c, native, p));
    LOOP_BARRIER_FORMS.with_borrow_mut(|forms| forms.truncate(mark));
    paired_or_refused(chosen, paired, hash, lower::host_max_wave_is_32())
}

fn paired_or_refused(
    chosen: Result<HostShader, ShaderError>,
    paired: Option<Result<(HostShader, Option<u32>), ShaderError>>,
    hash: u64,
    host_wave32: bool,
) -> Result<HostShader, ShaderError> {
    let data_refusal = paired.as_ref().and_then(lane_pair_data_refusal);
    let why = match paired {
        None => return chosen,
        Some(Ok((shader, wave))) if wave != Some(64) => return Ok(shader),
        Some(_) if !host_wave32 => return chosen,
        Some(Ok(_)) => "the paired form asks for 64-lane waves".to_owned(),
        Some(Err(ShaderError::Unsupported { what, .. })) => what.to_owned(),
        Some(Err(e)) => e.to_string(),
    };
    settled(
        Err(ShaderError::Unsupported {
            offset: 0,
            what: kept_text(format!(
                "program {hash:016x}: a group barrier in a loop each lane leaves on its own, in a group of one \
                 console wave run as two 32-lane host waves; lane pairs refused: {why}"
            )),
        }),
        data_refusal,
    )
}

fn kept_text(text: String) -> &'static str {
    static KEPT: std::sync::Mutex<std::collections::BTreeSet<&'static str>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut kept = KEPT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&known) = kept.get(text.as_str()) {
        return known;
    }
    let new: &'static str = Box::leak(text.into_boxed_str());
    kept.insert(new);
    new
}

pub(super) fn one_console_wave(native: &NativeProgram) -> bool {
    native.wave64
        && matches!(native.io,
            crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64)
}

thread_local! {
    static LOOP_BARRIER_FORMS: std::cell::RefCell<Vec<Vec<u8>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn forms(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    // A program named in [`by_hash`]: each host wave as a wave of its own, where its wave-wide
    // values are the allocation idiom's ([`lower::wave_local`]), before the form that has the
    // two host waves exchange them.
    if by_hash::rule(c) == Some(by_hash::Rule::LocalWaves)
        && native.stage == HwStage::Cs
        && native.wave64
        && host_uses_wave32()
        && lower::wave_local(p, st).is_ok()
    {
        let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
        if matches!(&local, Ok((_, wave)) if *wave != Some(64)) {
            return local.map(|(shader, _)| shader);
        }
    }
    lower::take_needs();
    let original = emit_program(c, native, p, st, io, res);
    let original_needs = lower::take_needs();
    let mut seed_offsets: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for &b in &original_needs {
        if let Some(blk) = p.blocks.get(b) {
            seed_offsets.insert(blk.offset);
        }
    }
    if let Err(ShaderError::Unsupported { offset, what }) = &original
        && *offset != 0
        && (lower::needs_every_lane(what) || *what == lower::LANE_MASK)
    {
        seed_offsets.insert(*offset);
    }
    // A console wave64 compute program on a host that runs the console's waves (64 lanes,
    // AMD) refused where not every lane runs: try selective skip stripping first so unrelated
    // per-lane skips stay intact, then fall back to full early-out / skip stripping.
    if !host_uses_wave32()
        && native.stage == HwStage::Cs
        && native.wave64
        && matches!(&original, Err(ShaderError::Unsupported { what, .. }) if lower::needs_every_lane(what))
    {
        if selective_skips_enabled() {
            for deep in [false, true] {
                if let Some(shader) =
                    try_selective_skips(c, native, p, deep, &seed_offsets, |r| r.is_ok())
                {
                    return Ok(shader);
                }
            }
        }
        for form in [ir::without_early_outs(p), ir::without_skips(p, false), ir::without_skips(p, true)] {
            let Some(p) = form else { continue };
            let Ok(st) = structure::structure(&p) else { continue };
            let Ok(io) = io::raise(&p, native) else { continue };
            let Ok(res) = resource::track(&p, &native.layout, native.stage, Some(&st)) else { continue };
            let again = emit_program(c, native, &p, &st, &io, &res);
            if again.is_ok() {
                return again.map(|(shader, _)| shader);
            }
        }
    }
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => *wave == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own)
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE);
    let mut paired_err: Option<(usize, &'static str)> = None;
    if stuck && native.stage == HwStage::Cs && native.wave64 && host_uses_wave32() {
        let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
        // A program named in [`by_hash`]: as the console runs it, two console lanes to a
        // host thread ([`lane_pairs`]).
        if by_hash::rule(c) == Some(by_hash::Rule::LanePairs) {
            let paired = lane_pairs(c, native, p);
            if done(&paired) {
                return paired.map(|(shader, _)| shader);
            }
            paired_err = lane_pair_data_refusal(&paired);
        }
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs. Where the
        // wave operations are the allocation idiom ([`lower::wave_local`])
        // that is exact. Other programs are taken the same way last of all,
        // each half-wave giving its own results (approximate: a tile-wide
        // result becomes two half-tile ones).
        let idiom = |p: &ir::Program, st: &structure::Structured| match lower::wave_local(p, st) {
            Ok(()) => true,
            Err(_) => false,
        };
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        let form = |p: Option<ir::Program>| {
            p.and_then(|p| {
                let st = structure::structure(&p).ok()?;
                let io = io::raise(&p, native).ok()?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        // A program named in [`by_hash`]: as the console runs it. No skip is left out (a
        // lane the console keeps out of a region stays out of it), the per-lane branches
        // around its cross-lane code are the whole wave's ([`widen`]), and the two host
        // waves exchange there.
        if by_hash::rule(c) == Some(by_hash::Rule::WaveWide) {
            let again = widen(c, native, p, false, Some((st, io, res)));
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // A program named in [`by_hash`]: as the console runs it. No skip is left out (a
        // lane the console keeps out of a region stays out of it), the per-lane branches
        // around its cross-lane code are the whole wave's ([`widen`]), the two host waves
        // exchange there, and first-lane reads of values made of scalars need no exchange
        // ([`lower::with_made`]).
        if by_hash::rule(c) == Some(by_hash::Rule::WaveWideMade) {
            let again = lower::with_made(|| widen(c, native, p, false, Some((st, io, res))));
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        if selective_skips_enabled()
            && let Some(shader) = try_selective_skips(c, native, p, false, &seed_offsets, done)
        {
            return Ok(shader);
        }
        let forms = [form(ir::without_early_outs(p)), form(ir::without_skips(p, false))];
        for f in &forms {
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, native, p, st, io, res);
                if done(&again) {
                    return again.map(|(shader, _)| shader);
                }
            }
        }
        // The form with every skip left out that the code after it cannot see
        // ([`ir::without_skips`]): made where it is first tried (below), taken again last.
        let mut deep = None;
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        for exact in [true, false] {
            if !exact {
                // Selective deep skip stripping: strips only the skips/early-outs enclosing
                // cross-lane / LDS ops that blocked lowering, keeping unrelated per-lane skips
                // intact so empty waves still skip dead lighting/material/RT branches.
                if selective_skips_enabled()
                    && let Some(shader) =
                        try_selective_skips(c, native, p, true, &seed_offsets, done)
                {
                    return Ok(shader);
                }
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                let deep = deep.get_or_insert_with(|| form(ir::without_skips(p, true)));
                if let Some((p, st, io, res)) = &*deep {
                    let again = emit_program(c, native, p, st, io, res);
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
                // A program named in [`by_hash`]: as the console runs it. The branches around
                // its wave-wide values are taken by the whole console wave ([`widen`], on the
                // program as it is: no skip is left out, so a wave with no lane left for a
                // region stays out of it as on the console), and the two host waves exchange
                // those values there.
                if by_hash::rule(c) == Some(by_hash::Rule::ConsoleBranches) {
                    let again = lower::with_console_branches(|| widen(c, native, p, true, None));
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
            }
            if exact_only {
                continue;
            }
            // The program as it is before its other forms: a host wave on
            // its own may leave at an early-out as the console's wave does,
            // so nothing is gained by leaving the early-outs out, and
            // without them the lanes and groups the console drops after a
            // few loads walk every loop on whatever their records hold
            // (CS_Prop_BatchCull and CS_Tree_BatchCull: counts and offsets
            // read from the heap, in loops nested three deep).
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
            for f in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
        }
        if !exact_only {
            // Last: every mask and lane read per host wave.
            for f in &forms {
                if let Some((p, st, io, res)) = f {
                    let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
            let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
            if done(&local) {
                return local.map(|(shader, _)| shader);
            }
        }
        // Last of all: the per-lane branches around the places still stopped taken as the
        // console takes them, by the whole wave at once ([`widen`]), at two group barriers per
        // such branch, for a program every other form left at 64 lanes. It comes after every
        // other form because it puts group barriers inside branches and loops, and four runs
        // lost the card in a submission of two programs that had just moved to it
        // (`ptfx_CS_lightAtlas_Sprite` and `_Trail`); those programs are taken by an earlier
        // form and never get here. A program left at 64 lanes is refused by a host of 32-lane
        // waves (its pipeline fails, E_INVALIDARG on an RTX 5070), so it never runs either
        // way. On an RTX 5070 this brings `CS_Tiling_Generate_Opaque` and `CS_Visibility` to
        // 32 lanes.
        let deep = deep.get_or_insert_with(|| form(ir::without_skips(p, true)));
        let bases = [
            deep.as_ref().map(|f| &f.0),
            forms[1].as_ref().map(|f| &f.0),
            forms[0].as_ref().map(|f| &f.0),
            Some(p),
        ];
        if let Some(base) = bases.into_iter().flatten().next() {
            let first = std::ptr::eq(base, p).then_some((st, io, res));
            let again = widen(c, native, base, false, first);
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // Still at 64 lanes: the host refuses the pipeline (E_INVALIDARG) and the program
        // never runs. Once more without the cautious half of the stall guard of
        // `ir::without_skips` (a skip kept in front of any region that reads lanes and has a
        // loop; one in front of a loop that provably never ends for an empty wave stays): with
        // it CS_CalcRasterClassificationListCounts (eae3498e6553afa8) and its two variants
        // (67353810417f6c19, 4e9b58cc637d9272) keep the skip in front of the thread-0 prefix sum
        // over the group's waves (0xfb8 in eae3...), whose two loops are bounded by scalar
        // counters and end on any wave, and an RTX 4070 refused all three.
        if matches!(&original, Ok((_, Some(64)))) {
            if ir::stall_guard_off() {
                ir::note_still_wide();
            } else {
                let (again, wide) =
                    ir::without_stall_guard(|| emit_forms(c, native, p, st, io, res));
                if again.is_ok() && !wide {
                    return again;
                }
            }
        }
    }
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs), or a scalar descriptor joined there (`lower::Lower::split_join`): right
    // once the wave takes that skip together ([`widen`]; the lowering has named the skipped
    // blocks).
    let original = match original {
        Err(ShaderError::Unsupported { what, .. })
            if native.stage == HwStage::Cs && what == lower::LANE_MASK =>
        {
            let initial_needs = original_needs;
            let initial_wide = if initial_needs.is_empty() {
                Vec::new()
            } else {
                lower::branches_around_of(p, st, res, &initial_needs).unwrap_or_default()
            };
            let again = widen_with(c, native, p, false, initial_wide, Some((st, io, res)));
            match again {
                Ok(_) => again,
                // (a descriptor joined after a per-lane skip: each lane's own, non-uniform,
                // rather than no translation)
                Err(_) => lower::with_split_joins(|| emit_program(c, native, p, st, io, res)),
            }
        }
        other => other,
    };
    let original = original.map(|(shader, _)| shader);
    // Retry unsupported programs only. Threading can separate an unknown
    // register value from its apparent use on a mutually exclusive path.
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return settled(original, paired_err);
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return settled(original, paired_err);
    }
    let p = ir::thread_edges(p, &edges)?;
    let st = structure::structure(&p)?;
    let io = io::raise(&p, native)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let threaded = match emit_program(c, native, &p, &st, &io, &res) {
        // (a descriptor joined after a per-lane skip, as above: each lane's own rather than
        // no translation)
        Err(ShaderError::Unsupported { what, .. }) if what == lower::LANE_MASK => {
            lower::with_split_joins(|| emit_program(c, native, &p, &st, &io, &res))
        }
        r => r,
    }
    .map(|(shader, _)| shader);
    settled(threaded, paired_err)
}

fn lane_pair_data_refusal(
    paired: &Result<(HostShader, Option<u32>), ShaderError>,
) -> Option<(usize, &'static str)> {
    match paired {
        Err(ShaderError::Unsupported { offset, what }) if *what == lower::ONLY_DATA => {
            Some((*offset, *what))
        }
        _ => None,
    }
}

fn settled(
    r: Result<HostShader, ShaderError>,
    paired_err: Option<(usize, &'static str)>,
) -> Result<HostShader, ShaderError> {
    match (r, paired_err) {
        (Err(ShaderError::Unsupported { .. }), Some((offset, what))) => {
            Err(ShaderError::Unsupported { offset, what })
        }
        (r, _) => r,
    }
}

#[cfg(test)]
thread_local! {
    /// How many branches the last [`widen`] on this thread took wave-wide, for tests.
    pub(super) static WIDENED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come.
///
/// `per_lane_resources`: the resources are tracked on the per-lane form of the program
/// instead of the widened one. A waterfall loop is proven on what a lane knows where it
/// enters the loop ([`resource::track`]); inside a widened branch a lane knows nothing of
/// its own EXEC bit, the proof fails, and the loop's first-lane read would be exchanged
/// between the host waves inside a loop each lane leaves on its own. The loop is the same
/// console code either way: a lane in EXEC is served on the pass that reads its own value,
/// and a lane outside EXEC (which the per-lane form does not bring there) has every
/// instruction of the loop masked off and leaves after one pass.
fn widen(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    per_lane_resources: bool,
    first: Option<(&structure::Structured, &io::Io, &resource::Resources)>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    widen_with(c, native, p, per_lane_resources, Vec::new(), first)
}

/// [`widen`], with the branches of `initial_wide` wide from the first round on. `first`: the
/// caller's structure, IO and resources of `p` (`structure(p)`, no branch wide), taken for the
/// first round when it has none wide rather than made again.
fn widen_with(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    per_lane_resources: bool,
    initial_wide: Vec<usize>,
    first: Option<(&structure::Structured, &io::Io, &resource::Resources)>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && host_uses_wave32()) => {}
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => {}
        _ => return Err(NOT),
    }
    let mut wide: std::collections::HashSet<usize> = initial_wide.into_iter().collect();
    let per_lane = if per_lane_resources {
        let st = structure::structure(p)?;
        Some(resource::track(p, &native.layout, native.stage, Some(&st))?)
    } else {
        None
    };
    // (a first round with no branch wide is `structure(p)`: the caller's, when it has it)
    let mut first = first.filter(|_| !per_lane_resources && wide.is_empty());
    loop {
        let (made_st, made_io, tracked);
        let (st, io, res) = match first.take() {
            Some(f) => f,
            None => {
                made_st = structure::structure_wide(p, &wide)?;
                made_io = io::raise(p, native)?;
                let res = match &per_lane {
                    Some(res) => res,
                    None => {
                        tracked = resource::track(p, &native.layout, native.stage, Some(&made_st))?;
                        &tracked
                    }
                };
                (&made_st, &made_io, res)
            }
        };
        lower::take_needs();
        let r = emit_program(c, native, p, st, io, res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK && !needs.is_empty())
            || matches!(&r, Ok((_, Some(64)))) && !needs.is_empty();
        if !stuck {
            // The console-wave form ([`lower::with_made`]) gives every thread the console
            // wave's scalars only if none written where some lanes run is read where the
            // others run too (a thread that skipped the writer would hold another value):
            // refused otherwise.
            if lower::made_on() && r.is_ok() {
                let escapes = lower::scalar_escapes(p, st);
                if escapes.is_none_or(|e| !e.is_empty()) {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a scalar written where some lanes run, read where the others run",
                    });
                }
            }
            #[cfg(test)]
            WIDENED.set(wide.len());
            return r;
        }
        let more: Vec<usize> = lower::branches_around_of(p, st, res, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            #[cfg(test)]
            WIDENED.set(wide.len());
            return r;
        }
        wide.extend(more);
    }
}

/// The bits of a corner's vertex index in a mesh primitive export. The hardware's export
/// gives each corner ten bits: a 9-bit index and above it the corner's edge flag (bits 9,
/// 19 and 29), which is no part of the index. `LARP_MESH_EDGE_FLAGS=1` reads it so;
/// without it all ten bits are taken as the index, and a primitive with an edge flag set
/// names a vertex past the declared count and is culled.
fn corner_index_mask() -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("LARP_MESH_EDGE_FLAGS").is_some_and(|v| v == "1")) {
        0x1FF
    } else {
        0x3FF
    }
}

/// A console wave64 compute program for a host of 32-lane waves, exact and without a group
/// barrier in its body: the program as the console runs it, each host thread running two
/// console lanes.
///
/// Every branch on a lane mask is taken by the whole wave ([`structure::structure_wide`]
/// with all of them), so the lanes of a wave stay together from the first instruction to the
/// last as on the console, EXEC is a guard on each vector instruction, and a scalar register
/// holds the wave's one value. Lowered as for a host of 64-lane waves, that is the console's
/// program lane for lane. [`lower::with_lane_pairs`] then gives each host thread lanes `n` and
/// `n + 32` of a console wave: a host wave of 32 holds all 64, and a ballot, a reduction, a
/// first-lane read is the console wave's without anything crossing between host waves.
///
/// For a thread group of whole console waves that uses no group memory (the console waves of
/// a group then share nothing; each is a host wave of the group's `threads / 2` host
/// threads), or a group of one console wave that does: it is the one host wave, so each
/// lane of a pair reads and writes its own addresses of the group memory in the console's
/// order, and a group barrier, which all its threads reach together, is kept.
fn lane_pairs(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<(HostShader, Option<u32>), ShaderError> {
    let per_lane = structure::structure(p)?;
    let wide: std::collections::HashSet<usize> =
        (0..p.blocks.len()).filter(|&b| per_lane.wave_any.get(b).copied().flatten().is_some()).collect();
    let st = structure::structure_wide(p, &wide)?;
    let io = io::raise(p, native)?;
    let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
    lower::take_needs();
    let r = lower::with_lane_pairs(|| emit_program(c, native, p, &st, &io, &res));
    lower::take_needs();
    r
}

/// Tries stripping only the early-outs and pure `s_cbranch_execz` skips whose guarded region
/// contains a machine byte offset that blocked lowering, growing the offset set across up to 6
/// fixpoint rounds so unrelated per-lane skips remain intact.
fn try_selective_skips(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    deep: bool,
    seed: &std::collections::HashSet<usize>,
    done: impl Fn(&Result<(HostShader, Option<u32>), ShaderError>) -> bool,
) -> Option<HostShader> {
    if seed.is_empty() {
        return None;
    }
    let mut need = seed.clone();
    for _ in 0..6 {
        let Some(cur_p) = ir::without_skips_for(p, deep, Some(&need)) else {
            return None;
        };
        let Ok(st) = structure::structure(&cur_p) else {
            return None;
        };
        let Ok(io) = io::raise(&cur_p, native) else {
            return None;
        };
        let Ok(res) = resource::track(&cur_p, &native.layout, native.stage, Some(&st)) else {
            return None;
        };
        lower::take_needs();
        let again = emit_program(c, native, &cur_p, &st, &io, &res);
        let more_needs = lower::take_needs();
        if done(&again) {
            return again.ok().map(|(shader, _)| shader);
        }
        let before = need.len();
        for b in more_needs {
            if let Some(blk) = cur_p.blocks.get(b) {
                need.insert(blk.offset);
            }
        }
        if let Err(ShaderError::Unsupported { offset, what }) = &again
            && *offset != 0
            && (lower::needs_every_lane(what) || *what == lower::LANE_MASK)
        {
            need.insert(*offset);
        }
        if need.len() == before {
            return None;
        }
    }
    None
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    emit_for_binding(c, native, p, st, io, res, false)
}

fn emit_for_binding(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    relay_b: bool,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as the console container's PSV0 declares it, falling back
    // to DXC's defaults when no PSV0 is present; pixel inputs that are read
    // also get the mode their barycentrics say.
    let psv_modes = c
        .part(FourCC::PSV0)
        .and_then(|p| psv_interps(p.data, pixel));
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        let from_psv = psv_modes.as_ref().and_then(|m| {
            let key = match e.row {
                Some(r) => (true, r, e.col, 0),
                None => (false, 0, 0, e.kind),
            };
            m.get(&key).copied().filter(|&mode| mode != 0)
        });
        e.interp = from_psv.unwrap_or(match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        });
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            if !matches!(e.interp, 5 | 7) {
                e.interp = 5;
            }
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let parts = lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
    };
    let lowered = lower::with_idle_lds_reads(by_hash::idle_lds_reads(c), || {
        if relay_b {
            lower::lower_for_binding(&parts, true)
        } else {
            lower::lower(&parts)
        }
    });
    // Taken before the `?`, so a lowering that fails does not leave it set for the next one.
    let loop_barriers = lower::take_loop_barriers();
    let l = lowered?;
    if loop_barriers {
        LOOP_BARRIER_FORMS.with_borrow_mut(|forms| forms.push(l.dxil.clone()));
    }
    let wave_size = l.wave_size;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: l.half_views,
        half_accesses: l.half_accesses,
        lds_meetings: l.lds_meetings,
        constant_reads: l.constant_reads,
        slot_views: l.slot_views,
        promoted_cbvs: l.promoted_cbvs,
        promoted_srvs: l.promoted_srvs,
        promoted_table_srvs: l.promoted_table_srvs,
        promoted_bundle: l.promoted_bundle,
        promoted_samplers: l.promoted_samplers,
        promoted_table_uavs: l.promoted_table_uavs,
        raw_uav_shift_base: l.raw_uav_shift_base,
        packed_shifts: l.packed_shifts,
    };
    Ok((shader, wave_size))
}

/// Per-element interpolation modes from a console container's `PSV0` part,
/// keyed by `(allocated, row, col, unallocated_kind)`.
fn psv_interps(
    d: &[u8],
    inputs: bool,
) -> Option<std::collections::HashMap<(bool, u32, u8, u8), u8>> {
    use crate::dxbc::u32_at;
    let info_sz = u32_at(d, 0).ok()? as usize;
    if info_sz < 36 || 4 + info_sz > d.len() {
        return None;
    }
    let in_el = usize::from(*d.get(4 + 28)?);
    let out_el = usize::from(*d.get(4 + 29)?);
    let mut pos = 4 + info_sz;
    let res_cnt = u32_at(d, pos).ok()? as usize;
    pos += 4;
    if res_cnt > 0 {
        let res_sz = u32_at(d, pos).ok()? as usize;
        pos = pos.checked_add(4)?.checked_add(res_cnt.checked_mul(res_sz)?)?;
    }
    let str_len = u32_at(d, pos).ok()? as usize;
    pos = pos.checked_add(4)?.checked_add(str_len)?;
    let idx_cnt = u32_at(d, pos).ok()? as usize;
    pos = pos.checked_add(4)?.checked_add(idx_cnt.checked_mul(4)?)?;
    if pos >= d.len() {
        return Some(std::collections::HashMap::new());
    }
    let el_sz = u32_at(d, pos).ok()? as usize;
    pos += 4;
    if el_sz < 14 {
        return None;
    }
    let (start, count) = if inputs { (0, in_el) } else { (in_el, out_el) };
    let end = start.checked_add(count)?;
    if pos.checked_add(end.checked_mul(el_sz)?)? > d.len() {
        return None;
    }
    let mut out = std::collections::HashMap::with_capacity(count);
    for k in start..end {
        let e = &d[pos + k * el_sz..pos + (k + 1) * el_sz];
        let alloc = e[10] >> 6 & 1 != 0;
        let key = if alloc {
            (true, u32::from(e[9]), (e[10] >> 4) & 3, 0)
        } else {
            (false, 0, 0, e[11])
        };
        out.insert(key, e[13]);
    }
    Some(out)
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

/// Translate the pinned RDNA 4 reticle mesh producer into a non-mesh compute
/// shader and vertex shader consumer (RET-B; credit: Guru#3934). Never put
/// either result under the ordinary shader/PSO identity.
pub fn translate_reticle_b(container: &[u8]) -> Result<(HostShader, Vec<u8>), ShaderError> {
    let refuse = |what| ShaderError::Unsupported { offset: 0, what };
    if !host_is_amd() || !(lower::host_runs_wave64() || lower::host_can_wave64()) {
        return Err(refuse("B producer requires verified AMD Wave64"));
    }
    if container.len() != 9608
        || blake3::hash(container).to_hex().as_str()
            != "4cc64e0e379e2541432f68d50c56d5f117aaef7989bd48bb69ac40837540bc39"
    {
        return Err(refuse("not the pinned B producer"));
    }
    let c = Container::parse(container)?;
    let n = translated_program(&c)?;
    if n.stage != HwStage::Ms
        || !n.wave64
        || n.vgprs != 71
        || n.code.len() != 9024
        || n.used.len() != 13
        || by_hash::rule(&c).is_some()
        || by_hash::stripped_gone(&c)
    {
        return Err(refuse("B producer stage or structural rules changed"));
    }
    let p = crate::spill::build(&n)?;
    structure::without_live_quads(|| {
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &n.layout, n.stage, Some(&st))?;
        let i = io::raise(&p, &n)?;
        if p.blocks.len() != 45
            || i.exports.len() != 16
            || !st.left.is_empty()
            || !st.leaks.is_empty()
            || !st.revived.is_empty()
            || !st.wide.is_empty()
        {
            return Err(refuse("B lane graph changed"));
        }
        // Empty position, two conditional primitive writes, one complete export block.
        for (k, e) in i.exports.iter().enumerate() {
            let expected = match k {
                0 => (39, 2),
                1 => (39, 3),
                2 => (41, 9),
                _ => (43, k - 3),
            };
            if e.site != expected
                || e.compressed
                || st.guards[e.site.0][e.site.1].is_some()
                || (matches!(k, 1 | 2) != (e.target == io::Target::Primitive))
                || (k == 0
                    && (e.target != io::Target::Position(0)
                        || e.values.iter().any(Option::is_some)))
            {
                return Err(refuse("B vertex or primitive export changed"));
            }
        }
        lower::take_needs();
        lower::take_live_quads();
        let _rules = by_hash::enter(by_hash::rules(&c));
        let _hash = by_hash::enter_hash(by_hash::hash(&c));
        let _lowering = by_hash::enter_lowering(by_hash::lowering(&c));
        let (mut host, wave) = lower::with_forced_wave64(|| {
            with_promote_cbvs_disabled(|| {
                ir::with_gone(false, || emit_for_binding(&c, &n, &p, &st, &i, &res, true))
            })
        })?;
        let mut srvs = host.root_srvs.clone();
        srvs.sort_unstable();
        if wave != Some(64)
            || host.stage != HwStage::Ms
            || host.root_uavs != [247]
            || !host.root_cbvs.is_empty()
            || srvs != [3, 252, 253]
            || host.user_data_dwords() != 12
            || host.user_data.len() != 2
            || !host.samplers.is_empty()
            || !host.static_samplers.is_empty()
            || host.user_data.iter().any(|u| {
                u.root != crate::RootType::Table
                    || u.dword != 0
                    || !matches!((u.index, u.slot), (8, 0) | (9, 1))
            })
            || !host.root_indexed_views.is_empty()
        {
            return Err(refuse("unqualified B binding ABI"));
        }
        host.stage = HwStage::Cs;
        let mut link = relay::shape();
        for el in &mut link {
            el.usage = (1 << el.cols) - 1;
        }
        let vs = relay::consumer(link).map_err(refuse)?;
        Ok((host, vs))
    })
}

#[cfg(test)]
mod no_live_quads_tests {
    use super::{NoLiveQuads, parse_no_live_quads, read_kills_go_on, read_no_live_quads};

    const A: u64 = 0xc10e_7d95_d826_6d2a;
    const B: u64 = 0x43fc_2af1_f709_20f1;

    /// `LARP_KILLS_GO_ON` has no default by host: unset, off or not readable, it takes no
    /// program and is in no key, on an AMD host too, so a run without it is translated as
    /// before the switch. `all` and a list take what the same words take for
    /// `LARP_NO_LIVE_QUADS`, on any host.
    #[test]
    fn kills_go_on_takes_no_program_unless_it_is_asked_for() {
        for none in [None, Some(""), Some("  "), Some("0"), Some("off"), Some("junk"), Some("c10e7d95")] {
            let asked = read_kills_go_on(none);
            assert_eq!(asked, NoLiveQuads::None, "{none:?}");
            for amd in [false, true] {
                assert!(!asked.takes(amd, A) && !asked.takes(amd, B), "{none:?} amd={amd}");
                assert_eq!(asked.key(amd), None, "{none:?} amd={amd}");
            }
        }
        for all in ["1", "all", " ALL ", "all,c10e7d95d8266d2a"] {
            let asked = read_kills_go_on(Some(all));
            assert_eq!(asked, NoLiveQuads::All, "{all:?}");
            assert!(asked.takes(false, A) && asked.takes(true, B), "{all:?}");
            assert_eq!(asked.key(false).as_deref(), Some("all"), "{all:?}");
        }
        let asked = read_kills_go_on(Some("0xC10E7D95D8266D2A"));
        assert_eq!(asked, NoLiveQuads::Named(vec![A]));
        for amd in [false, true] {
            assert!(asked.takes(amd, A) && !asked.takes(amd, B));
        }
    }

    #[test]
    fn unset_takes_every_program_on_an_amd_host_and_none_on_another() {
        for unset in [None, Some(""), Some("  ")] {
            let asked = parse_no_live_quads(unset);
            assert_eq!(asked, NoLiveQuads::ByHost);
            assert!(asked.takes(true, A));
            assert!(!asked.takes(false, A));
        }
    }

    #[test]
    fn off_takes_none_and_all_takes_every_program_whatever_the_host() {
        for off in ["0", "off", "none", " OFF ", "false", "No"] {
            let asked = parse_no_live_quads(Some(off));
            assert_eq!(asked, NoLiveQuads::None, "{off:?}");
            assert!(!asked.takes(true, A) && !asked.takes(false, A));
        }
        for all in ["1", "on", "all", "All", "true", " YES "] {
            let asked = parse_no_live_quads(Some(all));
            assert_eq!(asked, NoLiveQuads::All, "{all:?}");
            assert!(asked.takes(true, A) && asked.takes(false, A));
        }
    }

    #[test]
    fn a_list_takes_the_programs_it_names_only_on_any_host() {
        let asked = parse_no_live_quads(Some(" C10E7D95D8266D2A , 43fc2af1f70920f1,c10e7d95d8266d2a,"));
        assert_eq!(asked, NoLiveQuads::Named(vec![B, A]));
        for amd in [false, true] {
            assert!(asked.takes(amd, A) && asked.takes(amd, B));
            assert!(!asked.takes(amd, A + 1));
        }
    }

    #[test]
    fn a_value_that_is_no_list_of_hashes_is_as_unset() {
        for bad in ["maybe", "c10e7d95", "c10e7d95d8266d2a,xyz", "c10e7d95d8266d2a;43fc2af1f70920f1", ",", "0,c10e7d95d8266d2a"] {
            assert_eq!(parse_no_live_quads(Some(bad)), NoLiveQuads::ByHost, "{bad:?}");
        }
    }

    #[test]
    fn hashes_may_be_written_with_0x() {
        let asked = parse_no_live_quads(Some("0xc10e7d95d8266d2a, 0X43FC2AF1F70920F1"));
        assert_eq!(asked, NoLiveQuads::Named(vec![B, A]));
        assert_eq!(parse_no_live_quads(Some("0XC10E7D95D8266D2A")), NoLiveQuads::Named(vec![A]));
        // Still 16 digits after the prefix.
        assert_eq!(parse_no_live_quads(Some("0xc10e7d95")), NoLiveQuads::ByHost);
        assert_eq!(parse_no_live_quads(Some("0x0c10e7d95d8266d2a")), NoLiveQuads::ByHost);
    }

    #[test]
    fn all_in_a_list_takes_every_program() {
        for all in ["all,c10e7d95d8266d2a", "c10e7d95d8266d2a, ALL", "yes,0x43fc2af1f70920f1", "all,xyz"] {
            let asked = parse_no_live_quads(Some(all));
            assert_eq!(asked, NoLiveQuads::All, "{all:?}");
            assert!(asked.takes(false, A) && asked.takes(true, B));
        }
    }

    #[test]
    fn the_entries_not_read_are_named_as_written() {
        let read = |value: &str| read_no_live_quads(Some(value)).1;
        assert_eq!(read("c10e7d95d8266d2a, XYZ ,c10e7d95"), ["XYZ", "c10e7d95"]);
        assert_eq!(read("all,Junk"), ["Junk"]);
        assert_eq!(read("0,c10e7d95d8266d2a"), ["0"]);
        // A word, a list of hashes or nothing leaves nothing unread.
        for read_all in ["", "0", "true", "all,c10e7d95d8266d2a", "0xc10e7d95d8266d2a,", ","] {
            assert!(read(read_all).is_empty(), "{read_all:?}");
        }
        assert!(read_no_live_quads(None).1.is_empty());
    }

    /// The cache's key holds the switch only where it takes a program, and one spelling of
    /// each choice: a host or run it changes nothing for keeps the translations it has, and
    /// one it changes something for is never served the other form's.
    #[test]
    fn the_cache_key_differs_exactly_where_the_translations_do() {
        let key = |value: Option<&str>, amd: bool| parse_no_live_quads(value).key(amd);
        // As before the switch: another vendor's host with it unset or off, an AMD host with it off.
        assert_eq!(key(None, false), None);
        assert_eq!(key(Some("0"), false), None);
        assert_eq!(key(Some("0"), true), None);
        // An AMD host's default is `all`, and is keyed as `all` asked for is.
        assert_eq!(key(None, true).as_deref(), Some("all"));
        assert_eq!(key(Some("ALL"), false), key(None, true));
        assert_eq!(key(Some("1"), true), key(None, true));
        assert_eq!(key(Some("yes"), false), key(None, true));
        assert_eq!(key(Some("all,c10e7d95d8266d2a"), false), key(None, true));
        // A list is keyed by its programs, however it is written.
        let list = key(Some("c10e7d95d8266d2a,43fc2af1f70920f1"), true);
        assert_eq!(list.as_deref(), Some("43fc2af1f70920f1,c10e7d95d8266d2a"));
        assert_eq!(key(Some(" 43FC2AF1F70920F1 ,c10e7d95d8266d2a, 43fc2af1f70920f1"), false), list);
        assert_eq!(key(Some("0x43fc2af1f70920f1,0XC10E7D95D8266D2A"), false), list);
        assert_ne!(list, key(Some("all"), true));
        assert_ne!(key(Some("c10e7d95d8266d2a"), true), list);
        // What is keyed takes programs, and what is not keyed takes none.
        for value in [None, Some("0"), Some("all"), Some("c10e7d95d8266d2a"), Some("junk")] {
            for amd in [false, true] {
                let asked = parse_no_live_quads(value);
                let takes_some = asked.takes(amd, A) || asked.takes(amd, B);
                assert_eq!(asked.key(amd).is_some(), takes_some, "{value:?} amd={amd}");
            }
        }
    }

    #[test]
    fn amd_unsafe_kills_go_on_exclusions_and_rdna4_detection() {
        use super::{AMD_UNSAFE_KILLS_GO_ON, kills_go_on_allowed, rdna4_device};
        const SAFE: u64 = 0x1111_2222_3333_4444;
        let all = read_kills_go_on(Some("all"));
        assert!(kills_go_on_allowed(&all, true, SAFE));
        for &h in &AMD_UNSAFE_KILLS_GO_ON {
            assert!(!kills_go_on_allowed(&all, true, h), "AMD must exclude {h:016x} under all");
            assert!(kills_go_on_allowed(&all, false, h), "non-AMD keeps {h:016x}");
        }
        let named = read_kills_go_on(Some("c10e7d95d8266d2a"));
        assert!(kills_go_on_allowed(&named, true, 0xc10e_7d95_d826_6d2a));

        assert!(rdna4_device(0x7550)); // Navi 48 (RX 9070 XT)
        assert!(rdna4_device(0x7590)); // Navi 44 (RX 9060 XT)
        assert!(!rdna4_device(0x744C)); // Navi 31 (RX 7900 XTX)
        assert!(!rdna4_device(0x73BF)); // Navi 21 (RX 6900 XT)
    }

    #[test]
    fn fast_fp_defaults_to_safe_0x19_on_amd_and_honors_overrides() {
        use super::{
            FAST_FP, FAST_FP_FULL, FAST_FP_SAFE, fast_fp_flags_for, parse_fast_fp_override,
            parse_shader_opt,
        };
        assert_eq!(FAST_FP, 1024);
        assert_ne!(parse_shader_opt(None) & FAST_FP, 0);
        assert_eq!(parse_shader_opt(Some("1023")) & FAST_FP, 0);
        assert_eq!(parse_shader_opt(Some("0x400")), FAST_FP);
        assert_eq!(fast_fp_flags_for(true, None), FAST_FP_SAFE);
        assert_eq!(fast_fp_flags_for(false, None), FAST_FP_FULL);
        assert_eq!(fast_fp_flags_for(true, parse_fast_fp_override(Some("1"))), FAST_FP_FULL);
        assert_eq!(fast_fp_flags_for(true, parse_fast_fp_override(Some("0"))), 0);
        assert_eq!(fast_fp_flags_for(false, parse_fast_fp_override(Some("safe"))), FAST_FP_SAFE);
        assert_eq!(fast_fp_flags_for(false, parse_fast_fp_override(Some("off"))), 0);
    }

    #[test]
    fn host_native_f16_resolution_matrix() {
        use super::{parse_host_native_f16_env, resolve_host_native_f16};
        assert_eq!(parse_host_native_f16_env(Some("0")), Some(false));
        assert_eq!(parse_host_native_f16_env(Some("off")), Some(false));
        assert_eq!(parse_host_native_f16_env(Some("1")), Some(true));
        assert_eq!(parse_host_native_f16_env(Some("on")), Some(true));
        assert_eq!(parse_host_native_f16_env(None), None);
        // Auto: NVIDIA and AMD RDNA 4 enable when hw supports it; older AMD and WARP stay off.
        assert!(resolve_host_native_f16(true, true, false, false, None));
        assert!(resolve_host_native_f16(true, false, true, false, None));
        assert!(!resolve_host_native_f16(true, false, false, false, None));
        assert!(!resolve_host_native_f16(true, false, true, true, None));
        assert!(!resolve_host_native_f16(false, false, true, false, None));
        assert!(!resolve_host_native_f16(true, false, true, false, Some(false)));
        assert!(resolve_host_native_f16(true, false, false, false, Some(true)));
    }
}
