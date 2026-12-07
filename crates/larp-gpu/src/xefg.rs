//! Native Intel XeSS Frame Generation (XeFG) DX12 SwapChain backend.
//!
//! Loads `libxess_fg.dll` directly from `LARP_XEFG_PATH` (or
//! `OptiScaler\libxess_fg.dll` / `xess\libxess_fg.dll` beside `larperzen.exe`),
//! creates an Intel XeFG proxy `IDXGISwapChain3` with native GPU pacing and
//! multi-frame interpolation (2x..N), and drives it directly from F10 without
//! touching PUNKScaler or `OptiScaler.ini`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Device, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{DXGI_SWAP_CHAIN_DESC1, IDXGIFactory2, IDXGISwapChain3};
use windows::core::{GUID, Interface};

const XEFG_SUCCESS: i32 = 0;
const XEFG_USE_MAX_INTERPOLATED: u32 = u32::MAX;

const INIT_FLAG_INVERTED_DEPTH: u32 = 1 << 0;
const INIT_FLAG_JITTERED_MV: u32 = 1 << 4;

const UI_MODE_AUTO: u32 = 0;
const UI_COMP_DISABLED: u32 = 0;
const UI_COMP_ENABLED: u32 = 1;

const RES_HUDLESS_COLOR: u32 = 0;
const RES_DEPTH: u32 = 1;
const RES_MOTION_VECTOR: u32 = 2;

const RV_UNTIL_NEXT_PRESENT: u32 = 0;

/// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE` (depth & motion vectors at rest).
const STATE_NON_PIXEL_SR: u32 = 0x40;
/// `D3D12_RESOURCE_STATE_COPY_DEST` (hudless copy at rest).
const STATE_COPY_DEST: u32 = 0x400;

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
struct Properties {
    required_descriptor_count: u32,
    temp_buffer_heap_size: u64,
    temp_texture_heap_size: u64,
    constant_buffer_size: u64,
    max_supported_interpolations: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct InitParams {
    app_swap_chain: *mut c_void,
    init_flags: u32,
    max_interpolated_frames: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: *mut c_void,
    buffer_heap_offset: u64,
    temp_texture_heap: *mut c_void,
    texture_heap_offset: u64,
    pipeline_library: *mut c_void,
    ui_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ResourceData {
    kind: u32,
    validity: u32,
    base: [u32; 2],
    size: [u32; 2],
    resource: *mut c_void,
    incoming_state: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FrameConstants {
    view_matrix: [f32; 16],
    proj_matrix: [f32; 16],
    jitter_x: f32,
    jitter_y: f32,
    mv_scale_x: f32,
    mv_scale_y: f32,
    reset_history: u32,
    frame_render_time: f32,
}

type Handle = *mut c_void;
type FnGetVersion = unsafe extern "C" fn(*mut Version) -> i32;
type FnGetProperties = unsafe extern "C" fn(Handle, *mut Properties) -> i32;
type FnCreateContext = unsafe extern "C" fn(*mut c_void, *mut Handle) -> i32;
type FnInitFromDesc = unsafe extern "C" fn(
    Handle,
    HWND,
    *const DXGI_SWAP_CHAIN_DESC1,
    *const c_void,
    *mut c_void,
    *mut c_void,
    *const InitParams,
) -> i32;
type FnGetSwapChainPtr = unsafe extern "C" fn(Handle, *const GUID, *mut *mut c_void) -> i32;
type FnTagResource = unsafe extern "C" fn(Handle, *mut c_void, u32, *const ResourceData) -> i32;
type FnTagConstants = unsafe extern "C" fn(Handle, u32, *const FrameConstants) -> i32;
type FnSetEnabled = unsafe extern "C" fn(Handle, u32) -> i32;
type FnSetPresentId = unsafe extern "C" fn(Handle, u32) -> i32;
type FnSetNumInterp = unsafe extern "C" fn(Handle, u32) -> i32;
type FnSetUiComp = unsafe extern "C" fn(Handle, u32) -> i32;
type FnSetLatencyReduction = unsafe extern "C" fn(Handle, *mut c_void) -> i32;
type FnXellCreateContext = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;

struct Api {
    get_properties: FnGetProperties,
    create_context: FnCreateContext,
    init_from_desc: FnInitFromDesc,
    get_swap_chain_ptr: FnGetSwapChainPtr,
    tag_resource: FnTagResource,
    tag_constants: FnTagConstants,
    set_enabled: FnSetEnabled,
    set_present_id: FnSetPresentId,
    set_num_interp: Option<FnSetNumInterp>,
    set_ui_comp: Option<FnSetUiComp>,
    set_latency_reduction: Option<FnSetLatencyReduction>,
    xell_create_context: Option<FnXellCreateContext>,
    version: String,
}

struct Active {
    handle: Handle,
    max_interp: u32,
    enabled: bool,
    current_interp: u32,
    ui_comp_on: bool,
    last_present: Option<Instant>,
    present_done: Option<Instant>,
    ema_ms: f32,
    hold_up: u32,
    hold_down: u32,
    kept: Vec<Box<dyn std::any::Any + Send>>,
    kept_hudless: Vec<ID3D12Resource>,
}

// SAFETY: XeFG swap chain handle is accessed exclusively under STATE lock on present thread.
unsafe impl Send for Active {}

static API: OnceLock<Result<Api, String>> = OnceLock::new();
static STATE: Mutex<Option<Active>> = Mutex::new(None);
static LIVE: AtomicBool = AtomicBool::new(false);
static DEFERRED_TO_PUNKSCALER: AtomicBool = AtomicBool::new(false);
static SHOWN_PER_FRAME: AtomicU32 = AtomicU32::new(1);
static MAX_INTERP: AtomicU32 = AtomicU32::new(1);

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: loaded module and null-terminated export name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("libxess_fg.dll has no {}", name.to_string_lossy())),
    }
}

fn find_dll() -> Result<String, String> {
    if let Ok(folder) = std::env::var("LARP_XEFG_PATH") {
        let f = folder.trim();
        if !f.is_empty() {
            let p = format!(r"{}\libxess_fg.dll", f.trim_end_matches(['\\', '/']));
            if std::path::Path::new(&p).is_file() {
                return Ok(p);
            }
            return Err(format!("no {p}"));
        }
    }
    let exe = std::env::current_exe().map_err(|e| format!("exe path unknown ({e})"))?;
    let dir = exe.parent().ok_or("exe has no parent dir")?;
    for rel in [r"OptiScaler\libxess_fg.dll", r"xess\libxess_fg.dll", "libxess_fg.dll"] {
        let p = dir.join(rel);
        if p.is_file() {
            return Ok(p.display().to_string());
        }
    }
    Err(format!("no libxess_fg.dll in {}\\OptiScaler or {}\\xess", dir.display(), dir.display()))
}

fn api() -> Result<&'static Api, &'static str> {
    API.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
        let path = find_dll()?;
        let w = wide(&path);
        // SAFETY: null-terminated path.
        let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if module.is_null() {
            return Err(format!("{path} could not be loaded"));
        }
        let m = module as usize;
        let version = export(m, c"xefgSwapChainGetVersion")
            .ok()
            .and_then(|p| {
                let f: FnGetVersion = unsafe { std::mem::transmute(p) };
                let mut v = Version::default();
                (unsafe { f(&mut v) } == XEFG_SUCCESS)
                    .then(|| format!("{}.{}.{}", v.major, v.minor, v.patch))
            })
            .unwrap_or_else(|| "1.x".to_owned());
        let api = unsafe {
            Api {
                get_properties: std::mem::transmute(export(m, c"xefgSwapChainGetProperties")?),
                create_context: std::mem::transmute(export(m, c"xefgSwapChainD3D12CreateContext")?),
                init_from_desc: std::mem::transmute(export(m, c"xefgSwapChainD3D12InitFromSwapChainDesc")?),
                get_swap_chain_ptr: std::mem::transmute(export(m, c"xefgSwapChainD3D12GetSwapChainPtr")?),
                tag_resource: std::mem::transmute(export(m, c"xefgSwapChainD3D12TagFrameResource")?),
                tag_constants: std::mem::transmute(export(m, c"xefgSwapChainTagFrameConstants")?),
                set_enabled: std::mem::transmute(export(m, c"xefgSwapChainSetEnabled")?),
                set_present_id: std::mem::transmute(export(m, c"xefgSwapChainSetPresentId")?),
                set_num_interp: export(m, c"xefgSwapChainSetNumInterpolatedFrames")
                    .ok()
                    .map(|p| std::mem::transmute(p)),
                set_ui_comp: export(m, c"xefgSwapChainSetUiCompositionState")
                    .ok()
                    .map(|p| std::mem::transmute(p)),
                set_latency_reduction: export(m, c"xefgSwapChainSetLatencyReduction")
                    .ok()
                    .map(|p| std::mem::transmute(p)),
                xell_create_context: std::path::Path::new(&path)
                    .parent()
                    .map(|d| d.join("libxell.dll"))
                    .filter(|p| p.is_file())
                    .and_then(|p| {
                        let wl = wide(&p.display().to_string());
                        let lm = LoadLibraryExW(wl.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH);
                        if lm.is_null() {
                            None
                        } else {
                            export(lm as usize, c"xellD3D12CreateContext")
                                .ok()
                                .map(|fn_ptr| std::mem::transmute::<usize, FnXellCreateContext>(fn_ptr))
                        }
                    }),
                version,
            }
        };
        Ok(api)
    })
    .as_ref()
    .map_err(|s| s.as_str())
}

/// Whether the native Intel XeFG proxy swap chain is active.
pub(crate) fn live() -> bool {
    LIVE.load(Acquire)
}

/// Maximum number of interpolated frames Intel XeFG reported (`1` = 2x, `3` = 4x, etc.).
pub(crate) fn max_interpolated() -> u32 {
    MAX_INTERP.load(Relaxed).max(1)
}

/// Frames shown per title frame right now (1 when off, 2..N when active).
pub(crate) fn shown_per_frame() -> u32 {
    SHOWN_PER_FRAME.load(Relaxed).max(1)
}

/// Whether F10 currently selects Intel XeFG (explicitly `xefg` = 5, or `default` = 0
/// when DLSS NGX is not available) and has frame generation turned on.
pub(crate) fn wants_present() -> bool {
    if !live() {
        return false;
    }
    if crate::dlssfg::asked_count() == 0 {
        return false;
    }
    match crate::dlssfg::asked_generator_raw() {
        5 => true,
        0 => !crate::dlssfg::dlss_available(),
        _ => false,
    }
}

/// Whether `dlssfg::dispatched` / `hudless` should capture frame inputs for XeFG.
pub(crate) fn wants_inputs() -> bool {
    wants_present()
}

/// Status string for the F10 menu when XeFG is the selected generator.
pub(crate) fn status() -> Option<String> {
    if crate::dlssfg::asked_generator_raw() == 5 && !live() {
        if DEFERRED_TO_PUNKSCALER.load(Acquire) {
            return Some(
                "Intel XeFG cedido a PUNKScaler (evita doble SwapChain); usa XeFG en PUNKScaler o FSR/MVFG en F10"
                    .to_owned(),
            );
        }
        return Some("Intel XeFG nativo no cargado (revisa bin\\OptiScaler\\libxess_fg.dll)".to_owned());
    }
    if !wants_present() {
        return None;
    }
    let ver = api().map(|a| a.version.as_str()).unwrap_or("?");
    let shown = shown_per_frame();
    let max_x = max_interpolated() + 1;
    let target = crate::dlssfg::target_fps();
    if target > 0 {
        Some(format!("Intel XeFG {ver} nativo (GPU-paced): auto {target} FPS -> {shown}x (máx {max_x}x)"))
    } else {
        Some(format!("Intel XeFG {ver} nativo (GPU-paced): {shown}x (máx {max_x}x)"))
    }
}

/// Returns `true` when PUNKScaler (`winmm.dll` + `OptiScaler.ini`) is already
/// configured to wrap the DXGI SwapChain with its own `XeFG` backend, so
/// LarperZen avoids creating a nested second XeFG SwapChain on top of it.
fn punkscaler_owns_xefg_swapchain() -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    let Some(dir) = exe.parent() else { return false };
    if !dir.join("winmm.dll").is_file() {
        return false;
    }
    let Ok(ini) = std::fs::read_to_string(dir.join("OptiScaler.ini")) else {
        return false;
    };
    let mut in_fg = false;
    let mut enabled = true;
    let mut fg_input_off = false;
    let mut fg_output_xefg = false;
    for raw in ini.lines() {
        let line = raw.split(';').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_fg = line[1..line.len() - 1].trim().eq_ignore_ascii_case("FrameGen");
            continue;
        }
        if !in_fg {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("Enabled") && val.eq_ignore_ascii_case("false") {
                enabled = false;
            } else if key.eq_ignore_ascii_case("FGInput") && val.eq_ignore_ascii_case("NoFG") {
                fg_input_off = true;
            } else if key.eq_ignore_ascii_case("FGOutput") && val.eq_ignore_ascii_case("XeFG") {
                fg_output_xefg = true;
            }
        }
    }
    enabled && !fg_input_off && fg_output_xefg
}

/// Creates an Intel XeFG proxy `IDXGISwapChain3` with native GPU pacing.
/// Returns `None` if disabled (`LARP_XEFG_SWAPCHAIN=0`), deferred to PUNKScaler's
/// own XeFG SwapChain, or if `libxess_fg.dll` fails.
pub(crate) fn create_swap_chain(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    factory: &IDXGIFactory2,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    let env = std::env::var("LARP_XEFG_SWAPCHAIN")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase());
    if env.as_deref().is_some_and(|v| matches!(v, "0" | "off" | "false")) {
        return None;
    }
    let forced = env.as_deref().is_some_and(|v| matches!(v, "1" | "on" | "true"));
    if !forced && punkscaler_owns_xefg_swapchain() {
        DEFERRED_TO_PUNKSCALER.store(true, Release);
        tracing::info!(
            "Intel XeFG: PUNKScaler already owns the XeFG SwapChain (OptiScaler.ini FGOutput=XeFG); \
             keeping plain DXGI SwapChain to avoid nested XeFG collision (set LARP_XEFG_SWAPCHAIN=1 to force)"
        );
        return None;
    }
    let api = match api() {
        Ok(a) => a,
        Err(why) => {
            tracing::info!("Intel XeFG SwapChain not loaded: {why}");
            return None;
        }
    };
    let mut handle: Handle = std::ptr::null_mut();
    let rc = unsafe { (api.create_context)(device.as_raw(), &mut handle) };
    if rc != XEFG_SUCCESS || handle.is_null() {
        tracing::warn!(rc, "Intel XeFG: xefgSwapChainD3D12CreateContext failed; falling back to plain swap chain");
        return None;
    }
    if let (Some(xell_create), Some(set_lr)) = (api.xell_create_context, api.set_latency_reduction) {
        let mut xell_ctx: *mut c_void = std::ptr::null_mut();
        let xrc = unsafe { xell_create(device.as_raw(), &mut xell_ctx) };
        if xrc == 0 && !xell_ctx.is_null() {
            let lrc = unsafe { set_lr(handle, xell_ctx) };
            tracing::info!(xell_rc = xrc, lr_rc = lrc, "Intel XeFG: attached XeLL latency reduction context");
        } else {
            tracing::warn!(xell_rc = xrc, "Intel XeFG: xellD3D12CreateContext failed");
        }
    }
    let mut props = Properties::default();
    let _ = unsafe { (api.get_properties)(handle, &mut props) };
    let max_interp = props.max_supported_interpolations.clamp(1, 5);
    let init_params = InitParams {
        app_swap_chain: std::ptr::null_mut(),
        init_flags: INIT_FLAG_INVERTED_DEPTH | INIT_FLAG_JITTERED_MV,
        max_interpolated_frames: XEFG_USE_MAX_INTERPOLATED,
        creation_node_mask: 0,
        visible_node_mask: 0,
        temp_buffer_heap: std::ptr::null_mut(),
        buffer_heap_offset: 0,
        temp_texture_heap: std::ptr::null_mut(),
        texture_heap_offset: 0,
        pipeline_library: std::ptr::null_mut(),
        ui_mode: UI_MODE_AUTO,
    };
    let rc = unsafe {
        (api.init_from_desc)(
            handle,
            hwnd,
            desc,
            std::ptr::null(),
            queue.as_raw(),
            factory.as_raw(),
            &init_params,
        )
    };
    if rc != XEFG_SUCCESS {
        tracing::warn!(rc, "Intel XeFG: xefgSwapChainD3D12InitFromSwapChainDesc failed; falling back to plain swap chain");
        return None;
    }
    let mut raw_sc: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { (api.get_swap_chain_ptr)(handle, &IDXGISwapChain3::IID, &mut raw_sc) };
    if rc != XEFG_SUCCESS || raw_sc.is_null() {
        tracing::warn!(rc, "Intel XeFG: xefgSwapChainD3D12GetSwapChainPtr failed; falling back to plain swap chain");
        return None;
    }
    // Start disabled until F10 asks for XeFG.
    let _ = unsafe { (api.set_enabled)(handle, 0) };
    // Re-query properties after init to get final max_supported_interpolations.
    let mut post_props = Properties::default();
    if unsafe { (api.get_properties)(handle, &mut post_props) } == XEFG_SUCCESS && post_props.max_supported_interpolations > 0 {
        MAX_INTERP.store(post_props.max_supported_interpolations.clamp(1, 5), Relaxed);
    } else {
        MAX_INTERP.store(max_interp, Relaxed);
    }
    let final_max = MAX_INTERP.load(Relaxed);
    tracing::info!(
        version = %api.version,
        max_interpolated = final_max,
        max_multiplier = format_args!("{}x", final_max + 1),
        "Intel XeFG: native GPU-paced DXGI swap chain created"
    );
    *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Active {
        handle,
        max_interp: final_max,
        enabled: false,
        current_interp: final_max,
        ui_comp_on: false,
        last_present: None,
        present_done: None,
        ema_ms: 33.3,
        hold_up: 0,
        hold_down: 0,
        kept: Vec::new(),
        kept_hudless: Vec::new(),
    });
    LIVE.store(true, Release);
    // SAFETY: `get_swap_chain_ptr` returned a COM reference to `IDXGISwapChain3`.
    Some(unsafe { IDXGISwapChain3::from_raw(raw_sc) })
}

/// Called before swap chain resize to safely disable interpolation.
pub(crate) fn resizing() {
    if !live() {
        return;
    }
    let Ok(api) = api() else { return };
    let mut slot = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(st) = slot.as_mut() {
        if st.enabled {
            let _ = unsafe { (api.set_enabled)(st.handle, 0) };
            st.enabled = false;
            SHOWN_PER_FRAME.store(1, Relaxed);
        }
        st.kept.clear();
        st.kept_hudless.clear();
    }
}

/// Called right before `swap_chain.Present(...)` on the present thread.
pub(crate) fn before_present(frame: u64, size: [u32; 2], shown: &ID3D12Resource) {
    if !live() {
        return;
    }
    let Ok(api) = api() else { return };
    let mut slot = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = slot.as_mut() else { return };

    // Always consume any pending hudless copy so stale copies never leak across frames.
    let hudless = crate::hudless::presented(shown);

    let active = wants_present();
    if !active {
        if st.enabled {
            let _ = unsafe { (api.set_enabled)(st.handle, 0) };
            st.enabled = false;
            SHOWN_PER_FRAME.store(1, Relaxed);
        }
        return;
    }

    let now = Instant::now();
    let dt_ms = st
        .last_present
        .map(|prev| now.duration_since(prev).as_secs_f32() * 1000.0)
        .unwrap_or(33.3)
        .clamp(2.0, 200.0);
    // Render time excludes time spent blocked inside XeFG's own `Present()` pacing,
    // preventing the self-referential latency/stutter feedback loop above 2x.
    let render_ms = st
        .present_done
        .map(|done| now.duration_since(done).as_secs_f32() * 1000.0)
        .unwrap_or(dt_ms)
        .clamp(1.0, 200.0);
    st.last_present = Some(now);
    st.ema_ms = st.ema_ms * 0.85 + dt_ms * 0.15;

    let inputs = crate::dlssfg::for_streamline();
    let Some(f) = inputs else {
        if st.enabled {
            let _ = unsafe { (api.set_enabled)(st.handle, 0) };
            st.enabled = false;
            SHOWN_PER_FRAME.store(1, Relaxed);
        }
        return;
    };

    let target_fps = crate::dlssfg::target_fps();
    let desired = if target_fps > 0 {
        crate::dlssfg::adaptive_step_pub(
            st.current_interp,
            st.max_interp,
            target_fps,
            st.ema_ms,
            &mut st.hold_up,
            &mut st.hold_down,
        )
    } else {
        crate::dlssfg::asked_count().clamp(1, st.max_interp)
    };

    if desired != st.current_interp {
        if let Some(set_num) = api.set_num_interp {
            let rc = unsafe { set_num(st.handle, desired) };
            if rc == XEFG_SUCCESS {
                st.current_interp = desired;
                tracing::info!(interpolated = desired, multiplier = format_args!("{}x", desired + 1), "Intel XeFG: interpolation count updated");
            } else {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    tracing::warn!(rc, desired, "Intel XeFG: xefgSwapChainSetNumInterpolatedFrames failed");
                }
            }
        }
    }

    let present_id = (frame as u32).max(1);
    let rc_pid = unsafe { (api.set_present_id)(st.handle, present_id) };
    if rc_pid != XEFG_SUCCESS {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(rc = rc_pid, present_id, "Intel XeFG: xefgSwapChainSetPresentId failed");
        }
    }

    let mv_scale = |v: f32| if v == 0.0 { 1.0 } else { v };
    let constants = FrameConstants {
        view_matrix: f.view_matrix_flat(),
        proj_matrix: f.proj_matrix_flat(),
        jitter_x: f.jitter()[0],
        jitter_y: f.jitter()[1],
        mv_scale_x: mv_scale(f.vectors_scale()[0]),
        mv_scale_y: mv_scale(f.vectors_scale()[1]),
        reset_history: u32::from(f.reset()),
        frame_render_time: render_ms,
    };
    let rc_const = unsafe { (api.tag_constants)(st.handle, present_id, &constants) };
    if rc_const != XEFG_SUCCESS {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(rc = rc_const, present_id, "Intel XeFG: xefgSwapChainTagFrameConstants failed");
        }
    }

    let depth_res = ResourceData {
        kind: RES_DEPTH,
        validity: RV_UNTIL_NEXT_PRESENT,
        base: [0, 0],
        size: f.render,
        resource: f.depth.as_raw(),
        incoming_state: STATE_NON_PIXEL_SR,
    };
    let mv_res = ResourceData {
        kind: RES_MOTION_VECTOR,
        validity: RV_UNTIL_NEXT_PRESENT,
        base: [0, 0],
        size: f.vectors_size,
        resource: f.vectors.as_raw(),
        incoming_state: STATE_NON_PIXEL_SR,
    };
    let rc_depth = unsafe { (api.tag_resource)(st.handle, std::ptr::null_mut(), present_id, &depth_res) };
    let rc_mv = unsafe { (api.tag_resource)(st.handle, std::ptr::null_mut(), present_id, &mv_res) };
    if rc_depth != XEFG_SUCCESS || rc_mv != XEFG_SUCCESS {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(rc_depth, rc_mv, present_id, "Intel XeFG: xefgSwapChainD3D12TagFrameResource (depth/mv) failed");
        }
    }

    let has_hudless = if let Some(h) = hudless {
        let hud_res = ResourceData {
            kind: RES_HUDLESS_COLOR,
            validity: RV_UNTIL_NEXT_PRESENT,
            base: [0, 0],
            size,
            resource: h.as_raw(),
            incoming_state: STATE_COPY_DEST,
        };
        let rc_hud = unsafe { (api.tag_resource)(st.handle, std::ptr::null_mut(), present_id, &hud_res) };
        if rc_hud != XEFG_SUCCESS {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(rc = rc_hud, present_id, "Intel XeFG: xefgSwapChainD3D12TagFrameResource (hudless) failed");
            }
        }
        st.kept_hudless.push(h);
        if st.kept_hudless.len() > 4 {
            st.kept_hudless.remove(0);
        }
        rc_hud == XEFG_SUCCESS
    } else {
        false
    };

    if has_hudless != st.ui_comp_on {
        if let Some(set_ui) = api.set_ui_comp {
            let _ = unsafe { set_ui(st.handle, if has_hudless { UI_COMP_ENABLED } else { UI_COMP_DISABLED }) };
            st.ui_comp_on = has_hudless;
        }
    }

    st.kept.push(f.keep);
    if st.kept.len() > 4 {
        st.kept.remove(0);
    }

    if !st.enabled {
        let rc = unsafe { (api.set_enabled)(st.handle, 1) };
        if rc == XEFG_SUCCESS {
            st.enabled = true;
            tracing::info!(
                interpolated = st.current_interp,
                multiplier = format_args!("{}x", st.current_interp + 1),
                hudless = has_hudless,
                "Intel XeFG: frame generation enabled on native GPU-paced swap chain"
            );
        } else {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(rc, "Intel XeFG: xefgSwapChainSetEnabled(1) failed");
            }
        }
    }
    SHOWN_PER_FRAME.store(if st.enabled { st.current_interp + 1 } else { 1 }, Relaxed);
}

/// Called immediately after `swap_chain.Present(...)` returns so the next frame's
/// `frameRenderTime` excludes XeFG's own GPU pacing block.
pub(crate) fn after_present() {
    if !live() {
        return;
    }
    if let Ok(mut slot) = STATE.lock() {
        if let Some(st) = slot.as_mut() {
            st.present_done = Some(Instant::now());
        }
    }
}
