//! Exact RET-B replacement producer compiler (credit: Guru#3934).
//! Replaces the problematic RDNA 4 reticle mesh shader with a compute producer +
//! vertex consumer via a private relay UAV/SRV slot so AMD driver crash protections
//! remain intact while restoring the missing weapon reticle.
use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::container::SigElement;
use super::shader::{Mesh, Shader};

const ROOT: u8 = 247; // private, space1; never claim a slot without collision and budget proof
const LANES: u32 = 128;
const STRIDE: u32 = 256;
const VALID: u32 = 236;
const IDX: u32 = 240;
const LIVE: u32 = 0x51A7_CE45;
const WIDTH: [u8; 17] = [4, 4, 4, 1, 4, 2, 4, 4, 4, 3, 3, 4, 4, 4, 4, 3, 3];
const SEM: [u32; 17] = [0, 0, 1, 2, 0, 5, 1, 4, 3, 20, 17, 24, 6, 7, 8, 21, 14];
const ROWS: [usize; 17] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

pub(super) fn shape() -> Vec<SigElement> {
    ROWS.iter()
        .map(|&i| SigElement {
            name: match i {
                0 => "SV_Position",
                1..=3 => "COLOR",
                _ => "TEXCOORD",
            }
            .into(),
            index: SEM[i],
            kind: if i == 0 { 3 } else { 0 },
            comp: if i == 3 { 5 } else { 9 },
            interp: match i {
                0 => 4,
                3 => 1,
                _ => 2,
            },
            row: Some(i as u32),
            col: 0,
            cols: WIDTH[i],
            usage: 0,
            half: matches!(i, 1 | 2 | 6 | 7 | 9 | 10 | 11 | 15 | 16),
        })
        .collect()
}

fn bin(s: &mut Shader, b: usize, op: Bin, a: V, k: u32) -> V {
    let k = s.m.i32(k);
    s.m.bin(b, op, a, k)
}

fn store(s: &mut Shader, b: usize, h: V, base: V, offset: u32, words: &[V]) {
    assert!(
        (1..=4).contains(&words.len())
            && offset.is_multiple_of(4)
            && offset + words.len() as u32 * 4 <= STRIDE
    );
    let address = bin(s, b, Bin::Add, base, offset);
    let ud = s.m.undef(s.t.i32);
    let mut v = [ud; 4];
    v[..words.len()].copy_from_slice(words);
    let mask = s.m.i8((1 << words.len()) - 1);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[h, address, ud, v[0], v[1], v[2], v[3], mask, align],
    );
}

fn load(s: &mut Shader, b: usize, h: V, base: V, offset: u32, count: u8) -> Vec<V> {
    assert!(
        (1..=4).contains(&count)
            && offset.is_multiple_of(4)
            && offset + u32::from(count) * 4 <= STRIDE
    );
    let address = bin(s, b, Bin::Add, base, offset);
    let mask = s.m.i8((1 << count) - 1);
    let align = s.m.i32(4);
    let ud = s.m.undef(s.t.i32);
    let rt = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
    let packet = s.op(
        b,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        rt,
        139,
        &[h, address, ud, mask, align],
    );
    (0..u32::from(count))
        .map(|i| s.m.extract(b, packet, i))
        .collect()
}

pub(super) struct Relay {
    h: V,
    base: V,
    lane: V,
    initialized: bool,
    writes: usize,
    block: Option<usize>,
    words: [Option<V>; 59],
}

type Check<T> = Result<T, &'static str>;

impl Relay {
    // Called in place of set_mesh_counts for fixed 128/128 only.
    pub(super) fn begin(s: &mut Shader, lane: V) -> Check<Self> {
        if !matches!(
            s.mesh,
            Some(Mesh {
                max_vertices: 128,
                max_primitives: 128,
                topology: 2
            })
        ) || s.threads != Some([LANES, 1, 1])
            || s.lds_dwords != 0
            || s.wave_size.is_some()
            || !s.inputs.is_empty()
            || !s.prims.is_empty()
            || s.geometry.is_some()
            || s.pixel
            || !s.root_uavs.is_empty()
            || s.outputs != shape()
        {
            return Err("unqualified source ABI");
        }
        let b = s.entry;
        let zero = s.m.i32(0);
        let g = s.op(b, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[zero]);
        let gi = bin(s, b, Bin::Shl, g, 7);
        let lid = s.m.bin(b, Bin::Add, gi, lane);
        let base = bin(s, b, Bin::Shl, lid, 8);
        let h = s.root_uav_handle(ROOT);
        // Clear the prior fence epoch's marker and initialize this primitive to degenerate.
        store(s, b, h, base, VALID, &[zero; 4]);
        Ok(Self {
            h,
            base,
            lane,
            initialized: false,
            writes: 0,
            block: None,
            words: [None; 59],
        })
    }

    // Pass EXACT lane and the three already-culled indices.
    pub(super) fn indices(&mut self, s: &mut Shader, b: usize, lane: V, idx: [V; 3]) -> Check<()> {
        if lane != self.lane || self.writes >= 2 || self.block.is_some() {
            return Err("unexpected index site");
        }
        self.writes += 1;
        store(s, b, self.h, self.base, IDX, &idx);
        Ok(())
    }

    // Called after half unpacking and .f32/int choice. Reject split or incomplete output blocks.
    pub(super) fn take(
        &mut self,
        s: &mut Shader,
        b: usize,
        lane: V,
        row: usize,
        col: u8,
        x: V,
    ) -> Check<()> {
        if self.writes != 2
            || row >= 17
            || col >= WIDTH[row]
            || self.initialized
            || lane != self.lane
            || *self.block.get_or_insert(b) != b
        {
            return Err("bad output site");
        }
        let at = WIDTH[..row].iter().map(|&w| w as usize).sum::<usize>() + col as usize;
        if self.words[at].is_some() {
            return Err("duplicate cell");
        }
        let x = match (row == 3, s.m.type_of(x)) {
            (true, t) if t == s.t.i32 => x,
            (false, t) if t == s.t.f32 => s.m.cast(b, Cast::Bitcast, x, s.t.i32),
            _ => return Err("wrong scalar type"),
        };
        self.words[at] = Some(x);
        s.outputs[row].usage |= 1 << col;
        if (row, col) == (3, 0) {
            let mut words = self
                .words
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or("incomplete row set")?;
            words.push(s.m.i32(LIVE));
            for (i, four) in words.chunks_exact(4).enumerate() {
                store(s, b, self.h, self.base, i as u32 * 16, four);
            }
            self.initialized = true;
        }
        Ok(())
    }

    // Only at compiler finalization; preserve semantic mesh identity during original math.
    pub(super) fn lower_to_cs(self, s: &mut Shader) -> Check<Vec<SigElement>> {
        if !self.initialized
            || self.writes != 2
            || s.root_uavs.as_slice() != [(ROOT, self.h)]
            || s.outputs.iter().any(|e| e.usage != (1 << e.cols) - 1)
        {
            return Err("unproven packet completion");
        }
        s.mesh = None;
        s.wave_size = Some(64); // requires native SM6.6 WaveSize(64) support, not silently narrowed.
        Ok(std::mem::take(&mut s.outputs))
    }
}

pub(super) fn consumer(outputs: Vec<SigElement>) -> Check<Vec<u8>> {
    let mut s = Shader::new(false);
    let mut want = shape();
    for row in &mut want {
        row.usage = (1 << row.cols) - 1;
    }
    if outputs != want {
        return Err("wrong PS link");
    }
    s.outputs = outputs;
    s.inputs.push(SigElement {
        name: "SV_VertexID".into(),
        index: 0,
        kind: 1,
        comp: 5,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    });
    let b = s.entry;
    let h = s.root_srv_handle(ROOT);
    let z = s.m.i32(0);
    let zz = s.m.i8(0);
    let ud = s.m.undef(s.t.i32);
    let id = s.op(b, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &[z, z, zz, ud]);
    let p = bin(&mut s, b, Bin::UDiv, id, 3);
    let c = bin(&mut s, b, Bin::URem, id, 3);
    let base = bin(&mut s, b, Bin::Shl, p, 8);
    let group = bin(&mut s, b, Bin::And, base, !32767u32);
    let indices = load(&mut s, b, h, base, IDX, 3);
    let limit = s.m.i32(LANES);
    let live = s.m.i32(LIVE);
    let mut good = s.m.bool(true);
    let mut src = z;
    for (k, x) in indices.into_iter().enumerate() {
        // Check BEFORE multiplying or reading. No group escape even under a corrupt packet.
        let valid = s.m.cmp(b, pred::IULT, x, limit);
        let x = s.m.select(b, valid, x, z);
        let offset = bin(&mut s, b, Bin::Shl, x, 8);
        let addr = s.m.bin(b, Bin::Add, group, offset);
        let marker = load(&mut s, b, h, addr, VALID, 1)[0];
        let complete = s.m.cmp(b, pred::EQ, marker, live);
        let yes = s.m.bin(b, Bin::And, valid, complete);
        good = s.m.bin(b, Bin::And, good, yes);
        let k = s.m.i32(k as u32);
        let mine = s.m.cmp(b, pred::EQ, c, k);
        src = s.m.select(b, mine, addr, src);
    }
    // All three corners agree; an uninitialized lane collapses the entire triangle.
    let read = s.m.new_block();
    let reject = s.m.new_block();
    let end = s.m.new_block();
    s.m.terminate(b, Term::CondBr(good, read, reject));
    let mut data = Vec::new();
    for k in 0..15 {
        data.extend(load(&mut s, read, h, src, k * 16, if k == 14 { 3 } else { 4 }));
    }
    s.m.terminate(read, Term::Br(end));
    s.m.terminate(reject, Term::Br(end));
    let mut n = 0;
    for row in ROWS {
        for col in 0..WIDTH[row] {
            let w = s.m.phi(end, s.t.i32);
            let fallback = if row == 0 && col == 3 {
                s.m.i32(1.0f32.to_bits())
            } else {
                z
            };
            s.m.set_phi(w, vec![(data[n], read), (fallback, reject)]);
            let (op, x) = if row == 3 {
                ("storeOutput.i32", w)
            } else {
                ("storeOutput.f32", s.m.cast(end, Cast::Bitcast, w, s.t.f32))
            };
            let i = s.m.i32(row as u32);
            let j = s.m.i8(col);
            s.op(end, op, Attr::NoUnwind, s.t.void, 5, &[i, z, j, x]);
            n += 1;
        }
    }
    assert_eq!(n, 59);
    s.m.terminate(end, Term::Ret);
    Ok(s.finish())
}
