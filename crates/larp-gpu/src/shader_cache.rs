//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use larp_pipeline::{Cache, Converter};
use larp_shader::emit::{HostShader, StaticSampler, UserData};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir.clone()) {
        Ok(cache) => {
            let _ = CACHE_DIR.set(dir);
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), of this file (the entries' encoding), of
/// the package version, and of the translation settings it runs with (the loop limit, the view heap's null slot and the
/// end of the title's slots there, the clean-up passes, and every
/// `LARP_` switch a translation reads, `larp_shader::SWITCHES`).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = larp_shader::emit::loop_limit();
        if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                limit,
                "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut hash = blake3::Hasher::new();
        for source in larp_shader::sources().iter().copied().chain([include_str!("shader_cache.rs")]) {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        hash.update(env!("CARGO_PKG_VERSION").as_bytes());
        hash.update(&limit.to_le_bytes());
        // So are the view heap's null slot (it differs by host GPU) and the
        // null slot that ends the title's slots there (it follows from the
        // host's own regions, `descriptor/host.rs`): a translation cached
        // with another clamp must not be served.
        crate::descriptor::host::probe_view_limit();
        hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
        // And whether the host runs waves of 32 (wave64 programs are made
        // for them then), whether AMD BVH atomic fences are active, and the
        // switches whose default differs under Wine (`LARP_LOOP_EXIT`,
        // `LARP_JOIN_EDGES`): their names in `SWITCHES` below see only what
        // the environment says.
        hash.update(&[
            u8::from(larp_shader::emit::host_uses_wave32()),
            u8::from(larp_shader::emit::host_uses_native_f16()),
            u8::from(larp_shader::emit::w32_barrier_opt()),
            u8::from(larp_shader::emit::selective_skips_enabled()),
            u8::from(larp_shader::emit::bvh_fences_enabled()),
            u8::from(larp_shader::emit::heap_first_lane_enabled()),
            u8::from(larp_shader::emit::loop_exit()),
            u8::from(larp_shader::emit::join_edges()),
            larp_shader::emit::host_float_bits() as u8,
            larp_shader::emit::host_rdna_float() as u8,
            u8::from(larp_shader::emit::smem_vec()),
            u8::from(larp_shader::emit::shader_d2()),
            u8::from(larp_shader::emit::vodka_passes()),
            u8::from(larp_shader::emit::gfx_reg_opt()),
            u8::from(larp_shader::emit::lighting_gates_enabled()),
            u8::from(larp_shader::emit::wave_fast_skip_enabled()),
            u8::from(larp_shader::emit::loop_lighting_gates_enabled()),
            u8::from(larp_shader::emit::pixel_wave_skip_enabled()),
            u8::from(larp_shader::emit::promote_bindings_enabled()),
            u8::from(larp_shader::emit::root_budget_guard()),
            u8::from(larp_shader::emit::amd_plain_branches_enabled()),
        ]);
        // So are the switches a translation reads: without them here a
        // run with a translator switch set is served the translations an
        // earlier run of the same executable cached with the switch unset.
        for name in larp_shader::SWITCHES {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        // And `LARP_NO_LIVE_QUADS` as it comes out on this host, an AMD card's default
        // included (the host device is made by now, as for the fences above): nothing when
        // it takes no program, so the keys of other hosts stay as they were.
        if let Some(value) = larp_shader::emit::no_live_quads_key() {
            hash.update(b"LARP_NO_LIVE_QUADS=");
            hash.update(value.as_bytes());
            hash.update(&[0]);
        }
        if larp_shader::emit::mesh_wave32_enabled() {
            hash.update(b"LARP_MESH_WAVE32=1\0");
        }
        // And which clean-up passes and Fast-FP mode ran over the translated code.
        hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
        hash.update(&[larp_shader::emit::fast_fp_flags()]);
        *hash.finalize().as_bytes()
    })
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
    translation(container, "shader.dxil", translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", translate)
}

/// Unpromoted translation fallback (for replacement shaders without promoted
/// sidecars or stages whose combined root signature overflows 64 DWORDs).
pub(crate) fn host_shader_unpromoted(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| {
        larp_shader::emit::with_promote_cbvs_disabled(|| {
            larp_shader::emit::translate(c).map_err(|e| e.to_string())
        })
    };
    translation(container, "shader-unpromoted.dxil", translate)
}

/// Unpromoted quad-masked pixel shader variant fallback.
pub(crate) fn host_shader_quad_masked_unpromoted(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| {
        larp_shader::emit::with_promote_cbvs_disabled(|| {
            larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string())
        })
    };
    translation(container, "shader-quad-mask-unpromoted.dxil", translate)
}

/// `LARP_INTERP_HIGH_HALF` (`report` or `1`, GIMZZY's larp fork v3.0.0): the translation
/// tally (`larp_shader::emit::interp_high_half_summary`) every 20 s while it changes. Started
/// at the first translation asked for, once; off: nothing (an unknown value said once).
fn interp_report_start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.load(Ordering::Relaxed) || STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    let (mode, unknown) = larp_shader::emit::interp_high_half_setting();
    if let Some(v) = unknown {
        tracing::warn!(value = v, "LARP_INTERP_HIGH_HALF: not report, 1 or 0; off");
    }
    if mode == larp_shader::emit::InterpHigh::Off {
        return;
    }
    tracing::info!(
        "interp high half (LARP_INTERP_HIGH_HALF={}): f16 pixel interpolations counted at translation{}; a line every 20 s while it changes",
        mode.name(),
        if mode == larp_shader::emit::InterpHigh::Live { " and written into the half op_sel[3] names" } else { "" }
    );
    let spawned = std::thread::Builder::new().name("larp-interp-report".into()).spawn(|| {
        let mut last = None;
        loop {
            std::thread::sleep(std::time::Duration::from_secs(20));
            let line = larp_shader::emit::interp_high_half_summary();
            if line.is_some() && line != last {
                tracing::info!("{}", line.as_deref().unwrap_or_default());
            }
            last = line;
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "interp high half: the report thread was not started");
    }
}

fn translation(
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    interp_report_start();
    match CACHE.get() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            larp_shader::emit::host_uses_wave32(),
            larp_shader::emit::differs_by_diagnostics(container),
            &larp_shader::emit::rules_for(container),
            container,
            translate,
        ),
        None => translate(container),
    }
}

/// The cache entry's converter: the build, host wave mode, diagnostics mark,
/// rules and container in ([`KEYED`] bytes before the container), the encoded
/// translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    /// The converter's name: the translation or its quad mask variant.
    id: &'static str,
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        // Version 3: VSH5 with promoted bindings + BLAKE3 entry integrity digest.
        3
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[KEYED..]).map_err(anyhow::Error::msg)?;
        let _zone = larp_tracy::zone!("shader cache: encode");
        Ok(encode(&shader))
    }
}

/// The key's bytes before the container: the build, the host wave mode, the
/// diagnostics mark and the rules.
const KEYED: usize = 32 + 1 + 1 + 32;

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], &[u8::from(wave32)], &[u8::from(diagnostics)], &rules[..], container].concat();
    debug_assert_eq!(input.len(), KEYED + container.len());
    let converter = Translate {
        id,
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        if let Some(dir) = CACHE_DIR.get()
            && !crate::cache_space::admit(dir, 0)
        {
            MISSES.fetch_add(1, Ordering::Relaxed);
            return (converter.translate)(container);
        }
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        let read = {
            let _zone = larp_tracy::zone!("shader cache: read");
            std::fs::read(&path).ok().and_then(|b| decode(&b))
        };
        if let Some(shader) = read {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache: {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "shader cache: entry unreadable, translated again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

/// The cache file format's name. `VSH5`: adds promoted root/table bindings,
/// `raw_uav_shift_base`, `packed_shifts`, and a trailing BLAKE3 integrity digest;
/// older formats are ignored and translated again.
const MAGIC: &[u8; 4] = b"VSH5";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    word(&mut out, s.promoted_cbvs.len() as u32);
    for &(b_reg, slot, entry) in &s.promoted_cbvs {
        word(&mut out, u32::from(b_reg));
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    word(&mut out, s.promoted_srvs.len() as u32);
    for &(t_reg, slot, entry, max_bytes) in &s.promoted_srvs {
        word(&mut out, u32::from(t_reg));
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
        word(&mut out, max_bytes);
    }
    word(&mut out, s.promoted_table_srvs.len() as u32);
    for &(t_reg, slot, entry, shape) in &s.promoted_table_srvs {
        word(&mut out, u32::from(t_reg));
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
        word(&mut out, u32::from(shape));
    }
    word(&mut out, u32::from(s.promoted_bundle));
    word(&mut out, s.promoted_samplers.len() as u32);
    for &(s_reg, slot, first, count) in &s.promoted_samplers {
        word(&mut out, u32::from(s_reg));
        word(&mut out, u32::from(slot));
        word(&mut out, first);
        word(&mut out, u32::from(count));
    }
    word(&mut out, s.promoted_table_uavs.len() as u32);
    for &(u_reg, slot, entry, shape) in &s.promoted_table_uavs {
        word(&mut out, u32::from(u_reg));
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
        word(&mut out, u32::from(shape));
    }
    word(&mut out, u32::from(s.packed_shifts));
    word(&mut out, u32::from(s.raw_uav_shift_base));
    let digest = blake3::hash(&out);
    out.extend_from_slice(digest.as_bytes());
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    let (body, stored_digest) = bytes.split_last_chunk::<{ blake3::OUT_LEN }>()?;
    if blake3::hash(body).as_bytes() != stored_digest {
        return None;
    }
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(body);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut promoted_cbvs = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        promoted_cbvs.push((
            u8::try_from(r.word()?).ok()?,
            u8::try_from(r.word()?).ok()?,
            r.word()?,
        ));
    }
    let n = r.word()? as usize;
    let mut promoted_srvs = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        promoted_srvs.push((
            u8::try_from(r.word()?).ok()?,
            u8::try_from(r.word()?).ok()?,
            r.word()?,
            r.word()?,
        ));
    }
    let n = r.word()? as usize;
    let mut promoted_table_srvs = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        promoted_table_srvs.push((
            u8::try_from(r.word()?).ok()?,
            u8::try_from(r.word()?).ok()?,
            r.word()?,
            u8::try_from(r.word()?).ok()?,
        ));
    }
    let promoted_bundle = u8::try_from(r.word()?).ok()?;
    let n = r.word()? as usize;
    let mut promoted_samplers = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        promoted_samplers.push((
            u8::try_from(r.word()?).ok()?,
            u8::try_from(r.word()?).ok()?,
            r.word()?,
            u8::try_from(r.word()?).ok()?,
        ));
    }
    let n = r.word()? as usize;
    let mut promoted_table_uavs = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        promoted_table_uavs.push((
            u8::try_from(r.word()?).ok()?,
            u8::try_from(r.word()?).ok()?,
            r.word()?,
            u8::try_from(r.word()?).ok()?,
        ));
    }
    let packed_shifts = r.word()? != 0;
    let raw_uav_shift_base = u8::try_from(r.word()?).ok()?;
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
        promoted_cbvs,
        promoted_srvs,
        promoted_table_srvs,
        promoted_bundle,
        promoted_samplers,
        promoted_table_uavs,
        raw_uav_shift_base,
        packed_shifts,
    })
}

#[cfg(test)]
#[path = "../../larp-shader/tests/page_boundaries/dispatch.rs"]
mod page_boundary;

#[cfg(test)]
#[test]
#[ignore = "requires D3D12 with shader model 6.6"]
fn page_boundary_shader_cache_replays_dispatch() {
    use larp_shader::emit::{self, host::Host};

    let host = Host::new().expect("D3D12 host");
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-boundary-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("create empty shader cache");
    let lookup = |cache: &Cache, container: &[u8], translate: fn(&[u8]) -> Result<HostShader, String>| {
        let build = build();
        cached(
            cache,
            "shader.dxil",
            build,
            emit::host_uses_wave32(),
            emit::differs_by_diagnostics(container),
            &emit::rules_for(container),
            container,
            translate,
        )
        .expect("load shader translation")
    };

    let before = counts();
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |bytes| emit::translate(bytes).map_err(|e| e.to_string()))
    });
    assert_eq!(counts(), (before.0, before.1 + 1), "cold dispatch must translate");

    let cache = Cache::open(&dir).expect("reopen populated shader cache");
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |_| panic!("disk cache did not serve the translation"))
    });
    assert_eq!(counts(), (before.0 + 1, before.1 + 1), "warm dispatch must load from disk");
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}
