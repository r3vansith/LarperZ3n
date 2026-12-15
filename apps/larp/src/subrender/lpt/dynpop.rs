//! `LARP_LPT_DYNAMIC_POP` (on by default since 1.4.1; `0` turns it off): the rules of the dynamic pop, kept apart
//! from the title's memory so they can be tested.
//!
//! - **Measured weights** ([`Times`]): each render phase's processor time,
//!   a moving average by (phase id, function), measured around the worker
//!   loop's call of `subrender_exec_task`. Until a phase has been measured it
//!   weighs what the fixed table says ([`seed`]).
//! - **At a batch's start**: phases that wait on a dependency which is
//!   already met are moved too, not only those that wait on nothing; at most
//!   [`cap`] phases are moved ahead.
//! - **At each pop** ([`pick`]): a worker about to take the queue's head
//!   takes instead the heaviest phase that is ready by now, if it weighs at
//!   least [`HEAVY_US`] and more than the head, or any ready one if the head
//!   still waits on its dependency. The rest keep their order.
//!
//! The guards: only a ready phase is moved (it does not wait on what is
//! still queued), only one fewer than 60 task numbers above the lowest still
//! queued (`REACH`: it does not wait on a list handed on through 64 places),
//! never past a null (the end of the batch), and while [`cap`] tasks taken
//! out of turn are still running, the workers take the queue as it is: two
//! of eight always take the head in the game's order.
//!
//! After LarpCeption's `LARP_LPT_DYNAMIC_POP` and `LARP_LPT_HOIST_DEP=cap6`
//! (github.com/larpalpatin/LarpCeption, by larpalpatin, GPL-3.0-or-later;
//! commits 35bfab6 and a521335, `apps/larp/src/subrender.rs`
//! `lpt_worker_lock_and_pick`, `lpt_ema_*`), with our window and chunk
//! reserve, a keyed table in place of their hashed slots, the cap counted
//! over both kinds of moved task, and the worker count read, not assumed.

use std::sync::atomic::{AtomicU64, Ordering};

/// A ready phase of at least this many microseconds is taken ahead of a
/// ready head that weighs less.
pub(super) const HEAVY_US: u32 = 3_000;
/// A measured time above this counts as this (a stall, not the phase).
const MOST_US: u32 = 50_000;
const SLOTS: usize = 512;
const PROBES: usize = 8;

/// How many tasks taken out of turn may run at once with `workers`
/// recording threads: two of them always take the queue as it is.
pub(super) fn cap(workers: usize) -> usize {
    workers.saturating_sub(2).max(1)
}

/// The render phases' measured times: a key (high 32 bits) and a moving
/// average in microseconds (low 32) a slot, found by open addressing.
pub(super) struct Times {
    slots: [AtomicU64; SLOTS],
}

/// A phase's key: never 0 (an empty slot).
fn key(pid: u32, fn_rva: usize) -> u32 {
    0x8000_0000 | ((((fn_rva >> 4) as u32) & 0x7F_FFFF) << 8) | (pid & 0xFF)
}

fn home(key: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B9) >> 23) as usize % SLOTS
}

impl Times {
    pub(super) const fn new() -> Self {
        Self { slots: [const { AtomicU64::new(0) }; SLOTS] }
    }

    /// The phase's moving average, if measured.
    pub(super) fn get(&self, pid: u32, fn_rva: usize) -> Option<u32> {
        let k = key(pid, fn_rva);
        for p in 0..PROBES {
            let v = self.slots[(home(k) + p) % SLOTS].load(Ordering::Relaxed);
            if v == 0 {
                return None;
            }
            if (v >> 32) as u32 == k {
                return Some(v as u32);
            }
        }
        None
    }

    /// A time measured for the phase: an eighth of it goes into the average
    /// (the first is taken whole). With every slot of its probe taken by
    /// others it is dropped.
    pub(super) fn add(&self, pid: u32, fn_rva: usize, us: u32) {
        let k = key(pid, fn_rva);
        let us = us.min(MOST_US);
        for p in 0..PROBES {
            let slot = &self.slots[(home(k) + p) % SLOTS];
            let mut v = slot.load(Ordering::Relaxed);
            if v == 0 {
                match slot.compare_exchange(0, (u64::from(k) << 32) | u64::from(us), Ordering::Relaxed, Ordering::Relaxed)
                {
                    Ok(_) => return,
                    Err(now) => v = now,
                }
            }
            if (v >> 32) as u32 == k {
                let old = v as u32;
                let next = ((u64::from(old) * 7 + u64::from(us)) >> 3) as u32;
                // Two workers on the same phase at once: the last one's average stays.
                slot.store((u64::from(k) << 32) | u64::from(next), Ordering::Relaxed);
                return;
            }
        }
    }
}

/// A phase's weight before it is measured, in microseconds: the 1.4 table
/// (phases that wait on nothing) and the heavy dependent ones LarpCeption
/// measured (76, 69).
pub(super) fn seed(pid: u32, fn_rva: usize) -> u32 {
    let w = match fn_rva {
        0x00f0_8d20 => 95,
        0x00dc_0120 => 59,
        _ => super::weight(pid, fn_rva),
    };
    u32::from(w) * 100
}

/// A queued entry as a worker about to pop sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Queued {
    /// Its number among the row's tasks; `None`: a null (the batch's end).
    pub number: Option<usize>,
    /// Whether its dependency is met (or it has none).
    pub ready: bool,
    /// Its weight in microseconds.
    pub weight: u32,
}

/// The lowest task number in the queue (nulls aside).
pub(super) fn lowest(queue: &[Queued]) -> Option<usize> {
    queue.iter().filter_map(|q| q.number).min()
}

/// Whether the entry at `j` is to be looked at: before the first null and
/// fewer than `reach` numbers above `lowest`.
pub(super) fn in_reach(queue: &[Queued], j: usize, lowest: usize, reach: usize) -> bool {
    queue[..=j].iter().all(|q| q.number.is_some())
        && queue[j].number.is_some_and(|n| n < lowest.saturating_add(reach))
}

/// Which entry a worker about to pop takes: 0 (the head, as queued) or the
/// place of a ready one behind it. The caller checks the cap first.
pub(super) fn pick(queue: &[Queued], reach: usize) -> usize {
    let Some(head) = queue.first().filter(|h| h.number.is_some()) else {
        return 0;
    };
    let Some(lowest) = lowest(queue) else {
        return 0;
    };
    let mut best: Option<usize> = None;
    for (j, q) in queue.iter().enumerate().skip(1) {
        if q.number.is_none() {
            // Never past the batch's end.
            break;
        }
        if q.ready && q.weight > 0 && in_reach(queue, j, lowest, reach) && best.is_none_or(|b| q.weight > queue[b].weight)
        {
            best = Some(j);
        }
    }
    match best {
        Some(j) if !head.ready || (queue[j].weight >= HEAVY_US && queue[j].weight > head.weight) => j,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(number: usize, ready: bool, weight: u32) -> Queued {
        Queued { number: Some(number), ready, weight }
    }
    const NULL: Queued = Queued { number: None, ready: true, weight: 0 };

    #[test]
    fn times_are_kept_by_phase_and_function() {
        let t = Times::new();
        assert_eq!(t.get(67, 0xfd2d80), None);
        t.add(67, 0xfd2d80, 10_000);
        // LarpCeption's collision: other phases 67 of other functions.
        t.add(67, 0xfc5720, 30);
        t.add(67, 0xc4b6c0, 30);
        assert_eq!(t.get(67, 0xfd2d80), Some(10_000));
        assert_eq!(t.get(67, 0xfc5720), Some(30));
        t.add(67, 0xfd2d80, 2_000);
        assert_eq!(t.get(67, 0xfd2d80), Some(9_000), "an eighth of the new time");
        t.add(1, 0x15b4aa0, 900_000);
        assert_eq!(t.get(1, 0x15b4aa0), Some(MOST_US), "a stall counts as 50 ms");
    }

    #[test]
    fn a_full_probe_drops_the_time() {
        let t = Times::new();
        // Many phases, more than the table holds: none of the kept ones is wrong.
        for f in 0..2_000usize {
            t.add((f % 97) as u32, 0x100_0000 + f * 16, f as u32 + 1);
        }
        for f in 0..2_000usize {
            if let Some(us) = t.get((f % 97) as u32, 0x100_0000 + f * 16) {
                assert_eq!(us, f as u32 + 1);
            }
        }
    }

    #[test]
    fn seeds_cover_the_heavy_dependent_phases() {
        assert_eq!(seed(78, 0x93cd10), 13_500);
        assert_eq!(seed(76, 0xf08d20), 9_500);
        assert_eq!(seed(69, 0xdc0120), 5_900);
        assert_eq!(seed(1, 0x15b4aa0), 23_000);
        assert_eq!(seed(5, 0x123450), 0);
    }

    #[test]
    fn cap_keeps_two_workers_in_order() {
        assert_eq!(cap(8), 6);
        assert_eq!(cap(6), 4);
        assert_eq!(cap(2), 1);
        assert_eq!(cap(0), 1);
    }

    #[test]
    fn a_heavy_ready_phase_goes_first_the_rest_keep_order() {
        let queue = [q(10, true, 100), q(11, false, 9_000), q(12, true, 8_000), q(13, true, 4_000), NULL];
        assert_eq!(pick(&queue, 60), 2, "the heaviest ready one, not the unready heavier one");
        // Below 3 ms: the head stays first.
        let light = [q(10, true, 100), q(11, true, 2_999), NULL];
        assert_eq!(pick(&light, 60), 0);
        // Not heavier than the head: the head.
        let heavy_head = [q(10, true, 9_000), q(11, true, 8_000)];
        assert_eq!(pick(&heavy_head, 60), 0);
    }

    #[test]
    fn an_unready_head_is_passed_by_any_ready_phase() {
        let queue = [q(10, false, 5_000), q(11, false, 300), q(12, true, 200), q(13, true, 150)];
        assert_eq!(pick(&queue, 60), 2);
        // Nothing ready: the head (the worker waits on it as the game would).
        let none = [q(10, false, 5_000), q(11, false, 300)];
        assert_eq!(pick(&none, 60), 0);
        // Ready but weightless (never measured, not in the table): not moved.
        let weightless = [q(10, false, 5_000), q(11, true, 0)];
        assert_eq!(pick(&weightless, 60), 0);
    }

    #[test]
    fn never_past_a_null_or_out_of_reach() {
        let past_null = [q(10, false, 100), NULL, q(11, true, 9_000)];
        assert_eq!(pick(&past_null, 60), 0);
        // 70 numbers up from the lowest left: outside the window.
        let far = [q(10, true, 100), q(20, true, 200), q(80, true, 9_000)];
        assert_eq!(pick(&far, 60), 0);
        let near = [q(10, true, 100), q(20, true, 200), q(69, true, 9_000)];
        assert_eq!(pick(&near, 60), 2);
        // The lowest is counted over the whole queue, a moved one ahead of it included.
        let moved_ahead = [q(60, true, 100), q(5, true, 200), q(66, true, 9_000)];
        assert_eq!(pick(&moved_ahead, 60), 0);
        assert_eq!(pick(&[NULL, q(1, true, 9_000)], 60), 0, "a null at the head");
        assert_eq!(pick(&[], 60), 0);
    }

    /// A model of the recording threads: tasks queued in number order, a
    /// task waits at its start for its producer (an earlier task) and for
    /// an outside job, and holds its thread until every task `handoff` or
    /// more below it is done (the lists handed on through 64 places). A
    /// tick is 0.1 ms of work.
    #[derive(Clone)]
    struct Model {
        workers: usize,
        handoff: usize,
        reach: usize,
        cap: usize,
        dynamic: bool,
        /// (duration, outside job done at, producer)
        tasks: Vec<(u32, u32, Option<usize>)>,
    }

    impl Model {
        /// Ticks until every task is done; `None`: no progress for good.
        fn run(&self) -> Option<u32> {
            let n = self.tasks.len();
            let mut done = vec![false; n];
            let mut left: Vec<u32> = self.tasks.iter().map(|t| t.0).collect();
            let ready = |t: u32, i: usize, done: &[bool]| {
                self.tasks[i].1 <= t && self.tasks[i].2.is_none_or(|p| done[p])
            };
            // The batch's start: the heaviest ready ones moved (the top four, capped), as `plan`.
            let mut queue: Vec<usize> = (0..n).collect();
            let mut moved = vec![false; n];
            let mut active = 0usize;
            if self.dynamic {
                let weights: Vec<(u16, usize)> =
                    (0..n).map(|i| (if ready(0, i, &done) { (self.tasks[i].0 * 100) as u16 } else { 0 }, i)).collect();
                let mut order = vec![0usize; n];
                let mut by_weight = vec![false; n];
                assert_eq!(super::super::plan(&weights, 4.min(self.cap), self.reach, &mut order, Some(&mut by_weight)), n);
                queue = order.clone();
                for (k, &i) in order.iter().enumerate() {
                    if by_weight[k] {
                        moved[i] = true;
                        active += 1;
                    }
                }
            }
            let mut running: Vec<Option<(usize, bool)>> = vec![None; self.workers];
            let mut t = 0u32;
            let mut idle_ticks = 0;
            while done.iter().any(|d| !d) {
                let mut progressed = false;
                // Pops.
                for w in running.iter_mut().filter(|w| w.is_none()) {
                    if queue.is_empty() {
                        break;
                    }
                    let mut j = 0;
                    if self.dynamic && active < self.cap {
                        let view: Vec<Queued> = queue
                            .iter()
                            .map(|&i| q(i, ready(t, i, &done), self.tasks[i].0 * 100))
                            .collect();
                        j = pick(&view, self.reach);
                    }
                    let i = queue.remove(j);
                    // Moved at the batch's start: counted then. Moved now: counted now.
                    let out_of_turn = if std::mem::take(&mut moved[i]) {
                        true
                    } else if j > 0 {
                        active += 1;
                        true
                    } else {
                        false
                    };
                    *w = Some((i, out_of_turn));
                    progressed = true;
                }
                // Work.
                let snapshot = done.clone();
                for w in running.iter_mut() {
                    let Some((i, out_of_turn)) = *w else { continue };
                    let held = (0..i.saturating_sub(self.handoff - 1)).any(|m| !snapshot[m]);
                    if held || !ready(t, i, &snapshot) {
                        continue;
                    }
                    left[i] -= 1;
                    progressed = true;
                    if left[i] == 0 {
                        done[i] = true;
                        if out_of_turn {
                            active -= 1;
                        }
                        *w = None;
                    }
                }
                t += 1;
                let outside_pending = self.tasks.iter().any(|x| x.1 >= t);
                idle_ticks = if progressed || outside_pending { 0 } else { idle_ticks + 1 };
                if idle_ticks > 3 || t > 1_000_000 {
                    return None;
                }
            }
            Some(t)
        }
    }

    /// xorshift: the same cases every run.
    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn case(seed: &mut u64, dynamic: bool) -> Model {
        let workers = 2 + (rng(seed) % 7) as usize;
        let n = 10 + (rng(seed) % 60) as usize;
        let tasks = (0..n)
            .map(|i| {
                let heavy = rng(seed).is_multiple_of(6);
                let dur = if heavy { 30 + rng(seed) % 120 } else { 1 + rng(seed) % 12 } as u32;
                let outside = if rng(seed).is_multiple_of(3) { (rng(seed) % 80) as u32 } else { 0 };
                let producer = (i > 0 && rng(seed).is_multiple_of(4)).then(|| (rng(seed) % i as u64) as usize);
                (dur, outside, producer)
            })
            .collect();
        Model { workers, handoff: 8, reach: 6, cap: cap(workers), dynamic, tasks }
    }

    #[test]
    fn every_task_is_done_with_the_window_and_the_cap() {
        let mut seed = 0x2545_F491_4F6C_DD1D;
        for _ in 0..400 {
            let mut fifo = case(&mut seed, false);
            assert!(fifo.run().is_some(), "the game's own order finishes");
            fifo.dynamic = true;
            assert!(fifo.run().is_some(), "the dynamic pop finishes too: {:?}", fifo.tasks);
        }
    }

    #[test]
    fn heavy_late_ready_phases_start_earlier() {
        // LarpCeption's road: the heavy dependent phases sit at the batch's end and become ready
        // soon after its start; eight workers, light work in front of them.
        let mut tasks: Vec<(u32, u32, Option<usize>)> = (0..40).map(|_| (4, 0, None)).collect();
        for _ in 0..5 {
            tasks.push((60, 2, None));
        }
        let fifo = Model { workers: 8, handoff: 64, reach: 60, cap: cap(8), dynamic: false, tasks };
        let dynamic = Model { dynamic: true, ..fifo.clone() };
        let (a, b) = (fifo.run().unwrap(), dynamic.run().unwrap());
        assert!(b < a, "dynamic {b} ticks vs as queued {a}");
    }

    #[test]
    fn without_the_window_a_moved_task_can_hold_every_worker() {
        // Two workers; tasks 10 and 11 are heavy and ready, task 0 waits on an outside job a while.
        // Taken ahead of task 0, each holds its thread until task 0 (eight or more below) is done,
        // and task 0 is still queued: no progress for good.
        let mut tasks: Vec<(u32, u32, Option<usize>)> = (0..12).map(|_| (1, 0, None)).collect();
        tasks[0] = (1, 5, None);
        tasks[10] = (50, 0, None);
        tasks[11] = (50, 0, None);
        let open = Model { workers: 2, handoff: 8, reach: usize::MAX, cap: 2, dynamic: true, tasks: tasks.clone() };
        assert_eq!(open.run(), None, "no window, no cap: stuck");
        let guarded = Model { workers: 2, handoff: 8, reach: 6, cap: cap(2), dynamic: true, tasks };
        assert!(guarded.run().is_some());
    }
}
