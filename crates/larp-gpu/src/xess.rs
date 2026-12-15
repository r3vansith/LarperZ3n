//! Native Intel XeSS Super Resolution (DX12) in place of the title's
//! FidelityFX upscaler: loads `libxess.dll` directly from `LARP_XESS_PATH`
//! (or `OptiScaler\libxess.dll` / `xess\libxess.dll` beside `larperzen.exe`)
//! with zero dependency on PUNKScaler hooks.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;

use crate::ffx;
use crate::object::This;

const XESS_RESULT_SUCCESS: i32 = 0;

// xess_quality_settings_t
const QUALITY_ULTRA_PERFORMANCE: i32 = 100;
const QUALITY_PERFORMANCE: i32 = 101;
const QUALITY_BALANCED: i32 = 102;
const QUALITY_QUALITY: i32 = 103;
const QUALITY_ULTRA_QUALITY: i32 = 104;
const QUALITY_AA: i32 = 106;

// xess_init_flags_t
const FLAG_HIGH_RES_MV: u32 = 1 << 0;
const FLAG_INVERTED_DEPTH: u32 = 1 << 1;
const FLAG_EXPOSURE_SCALE_TEXTURE: u32 = 1 << 2;
const FLAG_LDR_INPUT_COLOR: u32 = 1 << 6;
const FLAG_JITTERED_MV: u32 = 1 << 7;
const FLAG_ENABLE_AUTOEXPOSURE: u32 = 1 << 8;

// FFX create flags mirrored from dlss.rs / fsr.rs
const FFX_HIGH_DYNAMIC_RANGE: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Coord {
    x: u32,
    y: u32,
}

#[repr(C)]
struct InitParams {
    output_resolution: Coord,
    quality_setting: i32,
    init_flags: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
}

#[repr(C)]
struct ExecuteParams {
    color: *mut c_void,
    velocity: *mut c_void,
    depth: *mut c_void,
    exposure_scale_tex: *mut c_void,
    responsive_mask: *mut c_void,
    output: *mut c_void,
    jitter_x: f32,
    jitter_y: f32,
    exposure_scale: f32,
    reset_history: u32,
    input_width: u32,
    input_height: u32,
    input_color_base: Coord,
    input_mv_base: Coord,
    input_depth_base: Coord,
    input_responsive_base: Coord,
    reserved0: Coord,
    output_color_base: Coord,
    descriptor_heap: *mut c_void,
    descriptor_heap_offset: u32,
}

type Handle = *mut c_void;
type FnGetVersion = unsafe extern "C" fn(*mut Version) -> i32;
type FnCreateContext = unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32;
type FnDestroyContext = unsafe extern "C" fn(Handle) -> i32;
type FnInit = unsafe extern "C" fn(Handle, *const InitParams) -> i32;
type FnExecute = unsafe extern "C" fn(Handle, *mut c_void, *const ExecuteParams) -> i32;
type FnSetVelocityScale = unsafe extern "C" fn(Handle, f32, f32) -> i32;

struct Api {
    create: FnCreateContext,
    destroy: FnDestroyContext,
    init: FnInit,
    execute: FnExecute,
    set_velocity_scale: Option<FnSetVelocityScale>,
    version: String,
}

static API: OnceLock<Api> = OnceLock::new();
static PREPARED: OnceLock<Result<String, String>> = OnceLock::new();
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: loaded module and null-terminated export name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("libxess.dll has no {}", name.to_string_lossy())),
    }
}

fn find_dll() -> Result<String, String> {
    if let Ok(folder) = std::env::var("LARP_XESS_PATH") {
        let f = folder.trim();
        if !f.is_empty() {
            let p = format!(r"{}\libxess.dll", f.trim_end_matches(['\\', '/']));
            if std::path::Path::new(&p).is_file() {
                return Ok(p);
            }
            return Err(format!("no {p}"));
        }
    }
    let exe = std::env::current_exe().map_err(|e| format!("exe path unknown ({e})"))?;
    let dir = exe.parent().ok_or("exe has no parent dir")?;
    for rel in [r"OptiScaler\libxess.dll", r"xess\libxess.dll", "libxess.dll"] {
        let p = dir.join(rel);
        if p.is_file() {
            return Ok(p.display().to_string());
        }
    }
    Err(format!("no libxess.dll in {}\\OptiScaler or {}\\xess", dir.display(), dir.display()))
}

pub fn prepare() -> Result<String, String> {
    PREPARED
        .get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
            crate::host::host().ok_or("no host D3D12 device")?;
            let path = find_dll()?;
            let w = wide(&path);
            // SAFETY: null-terminated path.
            let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
            if module.is_null() {
                return Err(format!("{path} could not be loaded"));
            }
            let m = module as usize;
            let (create, destroy, init, execute) = (
                export(m, c"xessD3D12CreateContext")?,
                export(m, c"xessDestroyContext")?,
                export(m, c"xessD3D12Init")?,
                export(m, c"xessD3D12Execute")?,
            );
            let set_velocity_scale = export(m, c"xessSetVelocityScale")
                .ok()
                .map(|p| unsafe { std::mem::transmute::<usize, FnSetVelocityScale>(p) });
            let ver = export(m, c"xessGetVersion")
                .ok()
                .and_then(|p| {
                    let f: FnGetVersion = unsafe { std::mem::transmute(p) };
                    let mut v = Version::default();
                    (unsafe { f(&mut v) } == XESS_RESULT_SUCCESS)
                        .then(|| format!("{}.{}.{}", v.major, v.minor, v.patch))
                })
                .unwrap_or_else(|| "2.x".to_owned());
            let api = unsafe {
                Api {
                    create: std::mem::transmute::<usize, FnCreateContext>(create),
                    destroy: std::mem::transmute::<usize, FnDestroyContext>(destroy),
                    init: std::mem::transmute::<usize, FnInit>(init),
                    execute: std::mem::transmute::<usize, FnExecute>(execute),
                    set_velocity_scale,
                    version: ver.clone(),
                }
            };
            let _ = API.set(api);
            Ok(format!("Intel XeSS {ver} ({path})"))
        })
        .clone()
}

pub fn ready() -> bool {
    PREPARED.get().is_some_and(Result::is_ok)
}

pub fn version() -> Option<String> {
    API.get().map(|a| a.version.clone())
}

struct Runtime {
    handle: Mutex<Handle>,
    output: [u32; 2],
    quality: i32,
    init_flags: u32,
}

unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

impl Drop for Runtime {
    fn drop(&mut self) {
        let Some(api) = API.get() else { return };
        let h = *self.handle.get_mut().unwrap_or_else(|e| e.into_inner());
        if !h.is_null() {
            unsafe { (api.destroy)(h) };
        }
    }
}

pub(crate) struct Context {
    runtime: Mutex<Option<Arc<Runtime>>>,
}

impl Context {
    pub(crate) fn new() -> Self {
        Self { runtime: Mutex::new(None) }
    }
}

fn quality_for(render: [u32; 2], output: [u32; 2]) -> i32 {
    if output[0] == 0 {
        return QUALITY_QUALITY;
    }
    let r = render[0] as f32 / output[0] as f32;
    match r {
        r if r >= 0.98 => QUALITY_AA,
        r if r >= 0.75 => QUALITY_ULTRA_QUALITY,
        r if r >= 0.64 => QUALITY_QUALITY,
        r if r >= 0.56 => QUALITY_BALANCED,
        r if r >= 0.48 => QUALITY_PERFORMANCE,
        _ => QUALITY_ULTRA_PERFORMANCE,
    }
}

fn make_runtime(output: [u32; 2], quality: i32, init_flags: u32) -> Result<Arc<Runtime>, String> {
    let api = API.get().ok_or("XeSS API not loaded")?;
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let mut handle: Handle = std::ptr::null_mut();
    let res = unsafe { (api.create)(host.device.as_raw(), &mut handle) };
    if res != XESS_RESULT_SUCCESS || handle.is_null() {
        return Err(format!("xessD3D12CreateContext failed ({res})"));
    }
    let params = InitParams {
        output_resolution: Coord { x: output[0], y: output[1] },
        quality_setting: quality,
        init_flags,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: std::ptr::null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: std::ptr::null_mut(),
        texture_heap_offset: 0,
        pipeline_library: std::ptr::null_mut(),
    };
    let res = unsafe { (api.init)(handle, &params) };
    if res != XESS_RESULT_SUCCESS {
        unsafe { (api.destroy)(handle) };
        return Err(format!("xessD3D12Init failed ({res})"));
    }
    tracing::info!(
        output = format_args!("{}x{}", output[0], output[1]),
        quality,
        flags = format_args!("{init_flags:#x}"),
        "XeSS: native DX12 context initialized"
    );
    Ok(Arc::new(Runtime {
        handle: Mutex::new(handle),
        output,
        quality,
        init_flags,
    }))
}

fn read<T: Copy>(base: *const u8, offset: usize) -> T {
    // SAFETY: caller passes a valid FFX DispatchUpscale descriptor.
    unsafe { base.add(offset).cast::<T>().read_unaligned() }
}

pub(crate) fn dispatch(ctx: &Context, ctx_flags: u32, desc: *const u8, title_list: This) -> u32 {
    let Some(api) = API.get() else { return ffx::ERROR };
    let resource = |offset: usize| read::<usize>(desc, offset) as This;
    let state_at = |offset: usize| read::<u32>(desc, offset + 0x28);
    let (color_t, depth_t, vectors_t, exposure_t, out_t) =
        (resource(0x18), resource(0x48), resource(0x78), resource(0xA8), resource(0x138));
    let jitter: [f32; 2] = [read(desc, 0x168), read(desc, 0x16C)];
    let scale: [f32; 2] = [read(desc, 0x170), read(desc, 0x174)];
    let render: [u32; 2] = [read(desc, 0x178), read(desc, 0x17C)];
    let upscale: [u32; 2] = [read(desc, 0x180), read(desc, 0x184)];
    let pre_exposure: f32 = read(desc, 0x194);
    let reset = read::<u8>(desc, 0x198) != 0;
    let planes: [f32; 2] = [read(desc, 0x19C), read(desc, 0x1A0)];
    let fov: f32 = read(desc, 0x1A4);

    let mut init_flags = 0u32;
    if ctx_flags & FFX_DISPLAY_RESOLUTION_MV != 0 {
        init_flags |= FLAG_HIGH_RES_MV;
    }
    if ctx_flags & FFX_DEPTH_INVERTED != 0 {
        init_flags |= FLAG_INVERTED_DEPTH;
    }
    if ctx_flags & FFX_MV_JITTERED != 0 {
        init_flags |= FLAG_JITTERED_MV;
    }
    if ctx_flags & FFX_HIGH_DYNAMIC_RANGE == 0 {
        init_flags |= FLAG_LDR_INPUT_COLOR;
    }
    if !exposure_t.is_null() {
        init_flags |= FLAG_EXPOSURE_SCALE_TEXTURE;
    } else if ctx_flags & FFX_AUTO_EXPOSURE != 0 {
        init_flags |= FLAG_ENABLE_AUTOEXPOSURE;
    }
    let quality = quality_for(render, upscale);

    let runtime = {
        let mut slot = ctx.runtime.lock().unwrap_or_else(|e| e.into_inner());
        let ok = slot
            .as_ref()
            .is_some_and(|r| r.output == upscale && r.quality == quality && r.init_flags == init_flags);
        if !ok {
            match make_runtime(upscale, quality, init_flags) {
                Ok(r) => *slot = Some(r),
                Err(why) => {
                    static SAID: AtomicBool = AtomicBool::new(false);
                    if !SAID.swap(true, Relaxed) {
                        tracing::error!("XeSS: {why}");
                    }
                    return ffx::ERROR;
                }
            }
        }
        slot.clone()
    };
    let Some(runtime) = runtime else { return ffx::ERROR };

    let mut code = ffx::ERROR;
    crate::list::with_state(title_list, |list, state| {
        crate::cardzones::own(list, "layer: upscaler (XeSS)");
        let slots = [
            (color_t, state_at(0x18), ffx::STATE_COMPUTE_READ, 0x40u32),
            (depth_t, state_at(0x48), ffx::STATE_COMPUTE_READ, 0x40u32),
            (vectors_t, state_at(0x78), ffx::STATE_COMPUTE_READ, 0x40u32),
            (exposure_t, state_at(0xA8), ffx::STATE_COMPUTE_READ, 0x40u32),
            (out_t, state_at(0x138), ffx::STATE_UNORDERED_ACCESS, 0x08u32),
        ];
        let mut moved = Vec::new();
        for &(res, st, need_ffx, need_d3d) in &slots {
            if !res.is_null() && crate::resource::host_side(res).is_some() && (st & need_ffx) == 0 {
                let from = if st & ffx::STATE_UNORDERED_ACCESS != 0 { 0x08 } else { 0x40 };
                if from != need_d3d {
                    crate::barriers::title_transition(list, res as usize, u32::MAX, from, need_d3d);
                    moved.push((res, from, need_d3d));
                }
            }
        }
        let color = crate::dlss::input_resource(list, color_t);
        let depth = crate::dlss::input_resource(list, depth_t);
        let vectors = crate::dlss::input_resource(list, vectors_t);
        let exposure = crate::dlss::input_resource(list, exposure_t);
        let out = crate::dlss::output_resource(list, out_t);

        let mut res_code = None;
        if let (Some(c), Some(d), Some(v), Some(o)) = (color, depth, vectors, out) {
            let h = runtime.handle.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(set_vel) = api.set_velocity_scale {
                let vx = if scale[0] == 0.0 { 1.0 } else { scale[0] };
                let vy = if scale[1] == 0.0 { 1.0 } else { scale[1] };
                unsafe { set_vel(*h, vx, vy) };
            }
            let exec = ExecuteParams {
                color: c.as_raw(),
                velocity: v.as_raw(),
                depth: d.as_raw(),
                exposure_scale_tex: exposure.map_or(std::ptr::null_mut(), |e| e.as_raw()),
                responsive_mask: std::ptr::null_mut(),
                output: o.as_raw(),
                jitter_x: jitter[0],
                jitter_y: jitter[1],
                exposure_scale: if pre_exposure.is_finite() && pre_exposure > 0.0 { pre_exposure } else { 1.0 },
                reset_history: u32::from(reset),
                input_width: render[0],
                input_height: render[1],
                input_color_base: Coord::default(),
                input_mv_base: Coord::default(),
                input_depth_base: Coord::default(),
                input_responsive_base: Coord::default(),
                reserved0: Coord::default(),
                output_color_base: Coord::default(),
                descriptor_heap: std::ptr::null_mut(),
                descriptor_heap_offset: 0,
            };
            res_code = Some(unsafe { (api.execute)(*h, list.list.as_raw(), &exec) });
        }
        for &(res, from, to) in &moved {
            crate::barriers::title_transition(list, res as usize, u32::MAX, to, from);
        }
        if let Some(rc) = res_code {
            state.after_foreign(list);
            list.hold(Box::new(runtime.clone()));
            if rc == XESS_RESULT_SUCCESS {
                EVALUATED.fetch_add(1, Relaxed);
                code = ffx::OK;
                crate::dlssfg::dispatched(
                    list,
                    title_list,
                    &crate::dlssfg::Dispatched {
                        depth: depth_t,
                        vectors: vectors_t,
                        depth_state: state_at(0x48),
                        vectors_state: state_at(0x78),
                        render,
                        upscale,
                        vectors_scale: scale,
                        jitter,
                        reset,
                        planes,
                        fov,
                        depth_inverted: ctx_flags & FFX_DEPTH_INVERTED != 0,
                        vectors_jittered: ctx_flags & FFX_MV_JITTERED != 0,
                        vectors_at_output: ctx_flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                    },
                );
            } else {
                FAILED.fetch_add(1, Relaxed);
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    tracing::error!(result = rc, "XeSS: xessD3D12Execute failed (said once)");
                }
            }
        }
    });
    code
}
