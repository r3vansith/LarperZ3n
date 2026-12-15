//! AMD-safe clean-up passes ported from vodka/DropItLikeItsHot (`LARP_VODKA_PASSES`,
//! default ON; `0`/`off`/`false`/`no` disables).
//!
//! Includes only the strictly orthogonal, semantics-preserving passes that complement
//! `opt.rs` without touching wave-uniformity assumptions (explicitly excludes
//! `WAVE_UNIFORM` / `fold_uniform_wave_reads`, which can cause GPU hangs on AMD RDNA):
//!
//! - [`Module::simplify_select_trees`]: collapses nested `select` chains (`select(c1,
//!   select(c2, a, b), b)` -> `select(c1 & c2, a, b)`, `select(c1, a, select(c2, a, b))`
//!   -> `select(c1 | c2, a, b)`, `i1 select(c1, c2 | x, x)` -> `(c1 & c2) | x`) and
//!   factors shared outer `select`/`and`/`or` operations out of single-use arms.
//! - [`Module::merge_linear_blocks`]: merges single-predecessor `Br(to)` linear blocks
//!   left behind after diamond folding.
//! - [`Module::narrow_raw_loads`]: trims a byte-addressed `rawBufferLoad.{i32,f32}`
//!   component mask down to `0..=max_extracted_lane` when only lower components are read.
//! - [`Module::dedup_barriers`]: eliminates redundant back-to-back `dx.op.barrier` calls
//!   in the same block with no intervening memory access or side-effectful call.

use super::super::{Bin, Const, Inst, Module, Op, Term, V, for_each_operand, successors};
use super::{Effect, map_operands, resolve};

impl Module {
    fn vodka_op_of(&self, v: V) -> Option<&Op> {
        let V::Inst(i) = v else { return None };
        Some(&self.insts[i as usize].op)
    }

    fn vodka_undef_value(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef))
    }

    fn vodka_rewrite_values(&mut self, repl: &[Option<V>]) {
        for blk in &mut self.blocks {
            blk.phis.retain(|&i| repl[i as usize].is_none());
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut self.insts[i as usize].op, |v| resolve(repl, v));
            }
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
        }
    }

    /// A byte-addressed `rawBufferLoad` (no element, alignment >= 4) of 1..=4 dwords:
    /// returns `(func, args, width)`.
    fn vodka_raw_read_args(&self, v: V) -> Option<(u32, &[V], u32)> {
        let Op::Call(f, args) = self.vodka_op_of(v)? else {
            return None;
        };
        if !matches!(
            self.funcs[*f as usize].name.as_str(),
            "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32"
        ) {
            return None;
        }
        let [_, _, at, element, mask, align] = args[..] else {
            return None;
        };
        // Structured accesses have different bounds (record stride).
        if !self.vodka_undef_value(element)
            || self.vodka_undef_value(at)
            || !self.int_k(align).is_some_and(|(bits, k)| bits == 32 && k >= 4)
        {
            return None;
        }
        let width = match self.int_k(mask) {
            Some((8, 1)) => 1,
            Some((8, 3)) => 2,
            Some((8, 7)) => 3,
            Some((8, 15)) => 4,
            _ => return None,
        };
        Some((*f, args, width))
    }

    /// Trims a byte-addressed `rawBufferLoad` mask down to `1..(max_lane + 1)` when every
    /// use of the load is a component `Extract` of lanes `0..=3` (no status lane `4`,
    /// no PHI/call use).
    pub(super) fn narrow_raw_loads(&mut self) {
        let reached = self.reached();
        // Per instruction: bitmask of extracted components 0..=3; 0xFF means pinned.
        let mut used_lanes = vec![0u8; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used_lanes[src as usize] = 0xFF;
                    }
                });
            }
            for &id in &blk.body {
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op {
                    if lane <= 3 {
                        if used_lanes[src as usize] != 0xFF {
                            used_lanes[src as usize] |= 1u8 << lane;
                        }
                    } else {
                        used_lanes[src as usize] = 0xFF;
                    }
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used_lanes[src as usize] = 0xFF;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                used_lanes[src as usize] = 0xFF;
            }
        }
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            for pos in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[pos];
                let lanes = used_lanes[id as usize];
                if lanes == 0 || lanes == 0xFF {
                    continue;
                }
                let Some((_, _, orig_w)) = self.vodka_raw_read_args(V::Inst(id)) else {
                    continue;
                };
                let max_lane = 31 - u32::from(lanes).leading_zeros();
                if max_lane + 1 < orig_w {
                    let new_mask = self.i8(((1u32 << (max_lane + 1)) - 1) as u8);
                    if let Op::Call(_, ref mut args) = self.insts[id as usize].op {
                        args[4] = new_mask;
                    }
                }
            }
        }
    }

    fn vodka_barrier_mode(&self, inst_idx: u32) -> Option<u32> {
        let Op::Call(f, args) = &self.insts[inst_idx as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name == "dx.op.barrier"
            && let Some(&mode) = args.get(1)
            && let Some((_, bits)) = self.int_k(mode)
        {
            return Some(bits as u32);
        }
        None
    }

    /// Of two consecutive `dx.op.barrier` calls in one block with no intervening memory
    /// access or side-effectful call, drops the one whose mode flags are a subset of the
    /// other's.
    pub(super) fn dedup_barriers(&mut self) {
        let effects = self.effects();
        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut keep = vec![true; body.len()];
            let mut last: Option<(usize, u32)> = None;
            let mut changed = false;
            for (pos, &inst_idx) in body.iter().enumerate() {
                if let Some(mode) = self.vodka_barrier_mode(inst_idx) {
                    if let Some((prev_pos, prev_mode)) = last {
                        if (prev_mode & mode) == mode {
                            keep[pos] = false;
                            changed = true;
                        } else if (prev_mode & mode) == prev_mode {
                            keep[prev_pos] = false;
                            last = Some((pos, mode));
                            changed = true;
                        } else {
                            last = Some((pos, mode));
                        }
                    } else {
                        last = Some((pos, mode));
                    }
                } else {
                    let sync_break = match &self.insts[inst_idx as usize].op {
                        Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => {
                            self.funcs[*f as usize].name == "dx.op.barrier"
                                || matches!(
                                    self.class(&effects, inst_idx),
                                    Effect::Reads | Effect::Writes | Effect::Lanes
                                )
                        }
                        _ => false,
                    };
                    if sync_break {
                        last = None;
                    }
                }
            }
            self.blocks[b].body = if changed {
                body.into_iter()
                    .zip(keep)
                    .filter_map(|(i, k)| k.then_some(i))
                    .collect()
            } else {
                body
            };
        }
    }

    /// Merges any block reached by a single unconditional jump into its predecessor.
    pub(super) fn merge_linear_blocks(&mut self) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let reached = self.reached();
        let mut incoming_edges = vec![0usize; self.blocks.len()];
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &to in successors(block.term).iter() {
                incoming_edges[to] += 1;
            }
        }
        let mut repl = vec![None; self.insts.len()];
        let mut changed = false;
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            while let Some(Term::Br(to)) = self.blocks[b].term {
                if to == 0 || to == b || incoming_edges[to] != 1 {
                    break;
                }
                // Guard against non-trivial single-edge PHI shapes.
                let phis_ok = self.blocks[to].phis.iter().all(|&i| {
                    matches!(&self.insts[i as usize].op, Op::Phi(inc) if inc.len() == 1)
                });
                if !phis_ok {
                    break;
                }
                let next = std::mem::take(&mut self.blocks[to]);
                for i in next.phis {
                    let Op::Phi(incoming) = &self.insts[i as usize].op else {
                        unreachable!("a join")
                    };
                    let &[(value, _)] = incoming.as_slice() else {
                        unreachable!("one incoming edge")
                    };
                    repl[i as usize] = Some(value);
                }
                self.blocks[b].body.extend(next.body);
                self.blocks[b].term = next.term;
                incoming_edges[to] = 0;
                for &succ in successors(next.term).iter() {
                    for &i in &self.blocks[succ].phis {
                        if let Op::Phi(incoming) = &mut self.insts[i as usize].op {
                            for (_, from) in incoming {
                                if *from == to {
                                    *from = b;
                                }
                            }
                        }
                    }
                }
                changed = true;
            }
        }
        if repl.iter().any(Option::is_some) {
            self.vodka_rewrite_values(&repl);
        }
        changed
    }

    /// Simplifies nested `select` trees and factors shared `select`/`&`/`|` operations out
    /// of single-use arms.
    pub(super) fn simplify_select_trees(&mut self) -> bool {
        let mut any_changed = false;
        let i1_ty = self.int(1);
        for _ in 0..4 {
            let reached = self.reached();
            let mut uses = vec![0u32; self.insts.len()];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            uses[u as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                    uses[u as usize] += 1;
                }
            }
            let mut round_changed = false;
            for b in 0..self.blocks.len() {
                if !reached[b] || self.blocks[b].body.is_empty() {
                    continue;
                }
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len());
                for i in old_body {
                    let ty = self.insts[i as usize].ty;
                    if let Op::Select(c, t, f) = self.insts[i as usize].op {
                        // 1. `select(c1, select(c2, a, b), b)` -> `select(c1 & c2, a, b)`
                        if let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[ti as usize].op
                            && b_arm == f
                        {
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, c, c2),
                            });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), a, f);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 2. `select(c1, a, select(c2, a, b))` -> `select(c1 | c2, a, b)`
                        if let V::Inst(fi) = f
                            && uses[fi as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[fi as usize].op
                            && a == t
                        {
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::Or, c, c2),
                            });
                            uses.push(1);
                            uses[fi as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), t, b_arm);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 3. `select(c1, or(c2, x), x)` (i1) -> `or(c1 & c2, x)`
                        if ty == i1_ty
                            && let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Bin(Bin::Or, oa, ob) = self.insts[ti as usize].op
                            && (oa == f || ob == f)
                        {
                            let c2 = if oa == f { ob } else { oa };
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, c, c2),
                            });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Bin(Bin::Or, V::Inst(m_id), f);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 4. Factor shared outer `select`/`&`/`|` out of both arms.
                        if let (V::Inst(ti), V::Inst(fi)) = (t, f)
                            && ti != fi
                            && (uses[ti as usize] == 1 || uses[fi as usize] == 1)
                        {
                            let factored = match (
                                &self.insts[ti as usize].op,
                                &self.insts[fi as usize].op,
                            ) {
                                (&Op::Select(d1, a1, b1), &Op::Select(d2, a2, b2))
                                    if d1 == d2 =>
                                {
                                    if a1 == a2 {
                                        Some((Op::Select(c, b1, b2), true, d1, a1))
                                    } else if b1 == b2 {
                                        Some((Op::Select(c, a1, a2), false, d1, b1))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some((inner_op, shared_true, d1, k)) = factored {
                                let s_id = self.insts.len() as u32;
                                self.insts.push(Inst { ty, op: inner_op });
                                uses.push(1);
                                uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                self.insts[i as usize].op = if shared_true {
                                    Op::Select(d1, k, V::Inst(s_id))
                                } else {
                                    Op::Select(d1, V::Inst(s_id), k)
                                };
                                new_body.push(s_id);
                                new_body.push(i);
                                round_changed = true;
                                continue;
                            }
                            if self.int_bits(ty).is_some()
                                && let (&Op::Bin(bop1, a1, b1), &Op::Bin(bop2, a2, b2)) = (
                                    &self.insts[ti as usize].op,
                                    &self.insts[fi as usize].op,
                                )
                                && bop1 == bop2
                                && matches!(bop1, Bin::And | Bin::Or)
                            {
                                let shared = if a1 == a2 {
                                    Some((a1, b1, b2))
                                } else if a1 == b2 {
                                    Some((a1, b1, a2))
                                } else if b1 == a2 {
                                    Some((b1, a1, b2))
                                } else if b1 == b2 {
                                    Some((b1, a1, a2))
                                } else {
                                    None
                                };
                                if let Some((k, o1, o2)) = shared {
                                    let s_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty,
                                        op: Op::Select(c, o1, o2),
                                    });
                                    uses.push(1);
                                    uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                    uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                    self.insts[i as usize].op = Op::Bin(bop1, k, V::Inst(s_id));
                                    new_body.push(s_id);
                                    new_body.push(i);
                                    round_changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                    new_body.push(i);
                }
                self.blocks[b].body = new_body;
            }
            if !round_changed {
                break;
            }
            any_changed = true;
        }
        any_changed
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Bin, Module, Op, Term, V};
    use crate::emit::shader::Shader;

    #[test]
    fn narrow_raw_loads_trims_unused_high_lanes() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let h = s.root_srv_handle(0);
        let zero = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        let mask15 = s.m.i8(15);
        let four = s.m.i32(4);
        let load = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h, zero, undef, mask15, four],
        );
        let x = s.m.extract(b, load, 0);
        let y = s.m.extract(b, load, 1);
        let sum = s.m.bin(b, Bin::Add, x, y);
        let g = s.m.global("out", s.t.i32, 3);
        s.m.store(b, g, sum);
        s.m.terminate(b, Term::Ret);

        s.m.narrow_raw_loads();
        let V::Inst(lid) = load else { unreachable!() };
        let Op::Call(_, ref args) = s.m.insts[lid as usize].op else {
            unreachable!()
        };
        assert_eq!(s.m.int_k(args[4]), Some((8, 3)));
    }

    #[test]
    fn dedup_barriers_drops_covered_consecutive_barrier() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let op80 = m.i32(80);
        let m9 = m.i32(9);
        let m8 = m.i32(8);
        m.call(b, bar, vec![op80, m8]);
        m.call(b, bar, vec![op80, m9]);
        m.terminate(b, Term::Ret);

        m.dedup_barriers();
        assert_eq!(m.blocks[b].body.len(), 1);
        assert_eq!(m.vodka_barrier_mode(m.blocks[b].body[0]), Some(9));
    }

    #[test]
    fn simplify_select_trees_collapses_nested_select() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let g1 = s.m.global("c1", s.t.i1, 3);
        let g2 = s.m.global("c2", s.t.i1, 3);
        let ga = s.m.global("a", s.t.i32, 3);
        let gb = s.m.global("b", s.t.i32, 3);
        let go = s.m.global("o", s.t.i32, 3);
        let c1 = s.m.load(b, g1);
        let c2 = s.m.load(b, g2);
        let a = s.m.load(b, ga);
        let bv = s.m.load(b, gb);
        let inner = s.m.select(b, c2, a, bv);
        let outer = s.m.select(b, c1, inner, bv);
        s.m.store(b, go, outer);
        s.m.terminate(b, Term::Ret);

        assert!(s.m.simplify_select_trees());
        let V::Inst(oid) = outer else { unreachable!() };
        let Op::Select(V::Inst(and_id), ta, fb) = s.m.insts[oid as usize].op else {
            panic!("expected collapsed select");
        };
        assert_eq!((ta, fb), (a, bv));
        assert!(matches!(s.m.insts[and_id as usize].op, Op::Bin(Bin::And, x, y) if x == c1 && y == c2));
    }

    #[test]
    fn merge_linear_blocks_joins_single_edge_chain() {
        let mut s = Shader::new(false);
        let b0 = s.entry;
        let b1 = s.m.new_block();
        let g = s.m.global("x", s.t.i32, 3);
        let k1 = s.m.i32(1);
        s.m.terminate(b0, Term::Br(b1));
        s.m.store(b1, g, k1);
        s.m.terminate(b1, Term::Ret);

        assert!(s.m.merge_linear_blocks());
        assert!(matches!(s.m.blocks[b0].term, Some(Term::Ret)));
        assert_eq!(s.m.blocks[b0].body.len(), 1);
    }
}
