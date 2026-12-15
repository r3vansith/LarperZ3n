//! `LARP_MESH_EXACT` (on since 1.4.1; `0` turns it off): mesh programs tell the host their own vertex and primitive
//! counts instead of the declared maxima. From vodka by skuza-oss (github.com/skuza-oss/vodka,
//! 0.6.1 at a3afc7a, GPL-3.0-or-later; its `crates/larp-shader/src/emit/meshexact.rs` and
//! `meshcounts.rs`, on there by default), read from its source and ported by hand: its live
//! form only (not its `report` and `verify` forms, which need a buffer the host reads).
//!
//! The console program sends its counts from thread 0 in one allocation request (`s_sendmsg`
//! 9, `m0 = vertices | primitives << 12`), inside a branch only thread 0 takes; DXIL wants one
//! `setMeshOutputCounts` that dominates every output write, with the same values in every
//! thread. The two count values are made in the block before that branch, which every lane
//! runs ([`plan`]): the call goes at that block's exit, with the counts clamped to the
//! declared maxima. A lane at or past a count writes no vertex or primitive there (a write
//! past the count is undefined on the host), and a primitive naming a vertex at or past the
//! vertex count is culled. A program without a plan keeps the maxima.
//!
//! A child module of `lower` (`#[path]`): the lowering's side is here too.

use std::collections::{HashMap, HashSet};

use super::Lower;
use super::super::bitcode::{Attr, pred};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, M0, Program, Reg, Value};

/// `LARP_MESH_EXACT`'s value: on unless `0` or `off` (`crate::emit::on_by_default`).
fn parse(v: Option<&str>) -> bool {
    crate::emit::on_by_default(v)
}

#[cfg(test)]
thread_local! {
    /// The switch on this thread, over the environment (tests).
    pub(crate) static TEST_MESH_EXACT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Whether the last mesh program lowered on this thread took its own counts.
    pub(crate) static TEST_MESH_TOOK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_MESH_EXACT` (on since 1.4.1; `0` turns it off, and mesh programs keep the declared
/// maxima as in 1.4). Part of the translation: in [`crate::SWITCHES`].
pub(super) fn mesh_exact_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_MESH_EXACT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var("LARP_MESH_EXACT").ok().as_deref()))
}

/// Where the counts are and where the call goes.
#[derive(Debug, Clone, Copy)]
pub(super) struct Plan {
    /// IR block D: the request block's immediate dominator; the call goes at its exit.
    pub block: usize,
    pub vertices: Value,
    pub primitives: Value,
}

const SHAPE: &str = "m0 shape";

/// The count plan of mesh program `p` whose exports lie in `export_blocks`, the request
/// being `s_sendmsg` `alloc_req`, or why there is none.
pub(super) fn plan(p: &Program, export_blocks: &HashSet<usize>, alloc_req: u16) -> Result<Plan, &'static str> {
    let requests: Vec<(usize, usize)> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, blk)| blk.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
        .filter(|(_, _, inst)| {
            inst.name() == "s_sendmsg" && matches!(inst.fields, Fields::Sopp { imm } if imm & 0xF == alloc_req)
        })
        .map(|(b, i, _)| (b, i))
        .collect();
    let &[(a, ri)] = &requests[..] else {
        return Err("requests");
    };
    let mut def: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def.insert(w, (b, i));
            }
        }
    }
    let inst_at = |(b, i): (usize, usize)| &p.blocks[b].insts[i];
    let scalar_src = |inst: &crate::ir::Inst, k: usize| -> Option<Value> {
        let Fields::Sop { src, .. } = &inst.fields else { return None };
        match src.get(k)? {
            &Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)),
            _ => None,
        }
    };
    // a value through its plain copies
    let moves = |mut v: Value| -> Value {
        for _ in 0..64 {
            match def.get(&v).map(|&s| inst_at(s)) {
                Some(inst) if inst.name() == "s_mov_b32" => match scalar_src(inst, 0) {
                    Some(w) => v = w,
                    None => break,
                },
                _ => break,
            }
        }
        v
    };
    let m0 = inst_at((a, ri)).read(Reg::S(M0)).ok_or(SHAPE)?;
    let or = def.get(&moves(m0)).map(|&s| inst_at(s)).ok_or(SHAPE)?;
    if or.name() != "s_or_b32" {
        return Err(SHAPE);
    }
    let sides = [scalar_src(or, 0).ok_or(SHAPE)?, scalar_src(or, 1).ok_or(SHAPE)?].map(moves);
    let shifted = |v: Value| -> Option<Value> {
        let inst = def.get(&v).map(|&s| inst_at(s))?;
        let Fields::Sop { src, .. } = &inst.fields else { return None };
        let by_12 = matches!(src.get(1), Some(Operand::Const(140)) | Some(Operand::Literal(12)));
        (inst.name() == "s_lshl_b32" && by_12).then(|| scalar_src(inst, 0)).flatten().map(moves)
    };
    let (vertices, primitives) = match (shifted(sides[0]), shifted(sides[1])) {
        (None, Some(pr)) => (sides[0], pr),
        (Some(pr), None) => (sides[1], pr),
        _ => return Err(SHAPE),
    };
    // V and P: made outside the request block (not by its instructions, not by its joins)
    let phis_a: HashSet<Value> = p.blocks[a].phis.iter().map(|phi| phi.value).collect();
    for v in [vertices, primitives] {
        if def.get(&v).is_some_and(|d| d.0 == a) || phis_a.contains(&v) {
            return Err(SHAPE);
        }
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let idom = crate::ir::idoms(&p.blocks, &order, &index);
    let d = idom[a];
    if d == usize::MAX || d == a {
        return Err("request in the entry");
    }
    // every block reached from the entry without passing D
    let without_d = reached(p, 0, d);
    if export_blocks.contains(&d) || export_blocks.iter().any(|&e| without_d[e]) {
        return Err("export not behind");
    }
    let ends = |b: usize| matches!(p.blocks[b].exit, Exit::End | Exit::Indirect);
    if d != 0 && (0..p.blocks.len()).any(|b| without_d[b] && ends(b)) {
        return Err("not every lane");
    }
    // D again from its own successors: a loop
    let mut again = vec![false; p.blocks.len()];
    let mut stack: Vec<usize> = p.blocks[d].exit.successors().to_vec();
    while let Some(b) = stack.pop() {
        if b == d {
            return Err("in a loop");
        }
        if !std::mem::replace(&mut again[b], true) {
            stack.extend(p.blocks[b].exit.successors());
        }
    }
    Ok(Plan { block: d, vertices, primitives })
}

/// The blocks reached from `from` without entering `avoid` (`from` itself counts unless it
/// is `avoid`).
fn reached(p: &Program, from: usize, avoid: usize) -> Vec<bool> {
    let mut seen = vec![false; p.blocks.len()];
    if from == avoid {
        return seen;
    }
    let mut stack = vec![from];
    seen[from] = true;
    while let Some(b) = stack.pop() {
        for s in p.blocks[b].exit.successors() {
            if s != avoid && !seen[s] {
                seen[s] = true;
                stack.push(s);
            }
        }
    }
    seen
}

impl Lower<'_> {
    /// Whether the count call and the culls wait for the plan's block. First drops a plan
    /// whose block lies behind a branch a stripped form left out, or that not every lane
    /// runs.
    pub(super) fn mesh_exact_live(&mut self) -> bool {
        if let Some(plan) = self.mesh_plan
            && (self.inner.get(plan.block).copied().flatten().is_some() || !self.all_lanes(plan.block))
        {
            self.mesh_plan = None;
        }
        #[cfg(test)]
        TEST_MESH_TOOK.set(Some(self.mesh_plan.is_some()));
        self.mesh_plan.is_some()
    }

    /// At the exit of the plan's block (the current block): the program's own counts,
    /// clamped to the declared maxima, the count call with them, and the culls of the
    /// primitives below the count before any lane exports its own.
    pub(super) fn mesh_counts_at(&mut self) -> Result<(), &'static str> {
        let Some(plan) = self.mesh_plan else { return Ok(()) };
        let mesh = self.s.mesh.ok_or("mesh counts outside a mesh program")?;
        let void = self.s.t.void;
        let counts = match (self.i32_of(plan.vertices), self.i32_of(plan.primitives)) {
            (Ok(v), Ok(p)) => Some((v, p)),
            _ => None,
        };
        let Some((vr, pr)) = counts else {
            // No value to take: the maxima, as without the switch (here, where the entry
            // block has none).
            self.mesh_plan = None;
            #[cfg(test)]
            TEST_MESH_TOOK.set(Some(false));
            let (v, p) = (self.s.m.i32(mesh.max_vertices), self.s.m.i32(mesh.max_primitives));
            let c = self.cur;
            self.s.op(c, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
            self.mesh_cull_below(mesh, p, false);
            return Ok(());
        };
        let c = self.cur;
        let (mv, mp) = (self.s.m.i32(mesh.max_vertices), self.s.m.i32(mesh.max_primitives));
        let v_in = self.s.m.cmp(c, pred::IULT, vr, mv);
        let v = self.s.m.select(c, v_in, vr, mv);
        let p_in = self.s.m.cmp(c, pred::IULT, pr, mp);
        let p = self.s.m.select(c, p_in, pr, mp);
        self.mesh_counts = Some((v, p));
        self.s.op(c, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
        self.mesh_cull_below(mesh, p, true);
        Ok(())
    }

    /// Every primitive below the count `p` starts culled (all indices 0: no area): lane `n`
    /// culls primitives `n`, `n + lanes`, ...; under `index < p` where lanes reach past the
    /// declared count, or everywhere with `always` (`p` the program's own count). As
    /// `mesh_prologue` does with the maxima.
    fn mesh_cull_below(&mut self, mesh: super::super::shader::Mesh, p: super::super::bitcode::V, always: bool) {
        let threads = self.s.threads.expect("mesh")[0];
        let void = self.s.t.void;
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        let passes = mesh.max_primitives.div_ceil(threads.max(1));
        for pass in 0..passes {
            let index = if pass == 0 {
                flat
            } else {
                let past = self.s.m.i32(pass * threads);
                self.s.m.bin(self.cur, super::super::bitcode::Bin::Add, flat, past)
            };
            let guard = (always || (pass + 1) * threads > mesh.max_primitives)
                .then(|| self.s.m.cmp(self.cur, pred::IULT, index, p));
            let at = self.begin_guarded(guard);
            self.s.op(self.cur, "emitIndices", Attr::NoUnwind, void, 169, &[index, z, z, z]);
            self.end_guarded(at, &[]);
        }
    }

    /// The guard of a lane's vertex (`primitive` false) or primitive write: also below the
    /// program's own count, where there is one.
    pub(super) fn mesh_count_guard(
        &mut self,
        flat: super::super::bitcode::V,
        primitive: bool,
        guard: Option<super::super::bitcode::V>,
    ) -> Option<super::super::bitcode::V> {
        let Some((v, p)) = self.mesh_counts else { return guard };
        let inside = self.s.m.cmp(self.cur, pred::IULT, flat, if primitive { p } else { v });
        Some(match guard {
            Some(g) => self.s.m.bin(self.cur, super::super::bitcode::Bin::And, g, inside),
            None => inside,
        })
    }

    /// A primitive's cull: also where it names a vertex at or past the program's own vertex
    /// count, where there is one.
    pub(super) fn mesh_count_cull(
        &mut self,
        culled: super::super::bitcode::V,
        indices: [super::super::bitcode::V; 3],
    ) -> super::super::bitcode::V {
        let Some((v, _)) = self.mesh_counts else { return culled };
        let c = self.cur;
        let mut past = culled;
        for i in indices {
            let k = self.s.m.cmp(c, pred::IUGE, i, v);
            past = self.s.m.bin(c, super::super::bitcode::Bin::Or, past, k);
        }
        past
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_switch_is_on_unless_turned_off() {
        assert!(super::parse(None));
        assert!(super::parse(Some(" 1 ")));
        assert!(super::parse(Some("on")));
        assert!(!super::parse(Some("0")));
        assert!(!super::parse(Some(" 0 ")));
        assert!(!super::parse(Some("off")));
    }
}
