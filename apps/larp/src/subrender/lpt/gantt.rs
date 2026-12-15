//! `LARP_SUBRENDER_GANTT=<file>` (off): every render phase a recording
//! thread runs, as a line of a CSV file (frame, thread, task number, phase
//! id, function, start and end in microseconds, and whether it was taken out
//! of turn), and a line a frame with the threads' spread: when the first
//! started and the last ended, the busiest and idlest thread's busy time,
//! and how far apart the threads' last ends are (the imbalance). The lines
//! go to a thread of their own through a channel; the recording threads
//! only time their phases. Off, one flag is read per phase (and only with
//! the worker loop's call already replaced for another switch).
//!
//! After LarpCeption's phase log and Gantt dump (`LARP_PHASE_LOG`,
//! `LARP_GANTT_FRAME`; github.com/larpalpatin/LarpCeption, by larpalpatin,
//! GPL-3.0-or-later; a521335, `crates/larp-core/src/phase.rs`), written anew
//! for the recording threads only.

use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::mpsc;

static ON: AtomicBool = AtomicBool::new(false);
static FRAME: AtomicU32 = AtomicU32::new(0);
static START: OnceLock<std::time::Instant> = OnceLock::new();
static SEND: OnceLock<mpsc::Sender<Rec>> = OnceLock::new();
static THREADS: AtomicU8 = AtomicU8::new(0);
thread_local! {
    /// This recording thread's number in the file (0: none yet).
    static THREAD: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// One phase run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Rec {
    pub frame: u32,
    pub thread: u8,
    /// Its number among the row's tasks (`u16::MAX`: not a row task).
    pub number: u16,
    pub pid: u32,
    pub fn_rva: u32,
    pub start_us: u64,
    pub end_us: u64,
    /// 0: as queued; 1: moved at the batch's start; 2: moved at a pop.
    pub moved: u8,
}

/// Whether the file is being written.
#[inline]
pub(super) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Microseconds since the first call (or the file's opening): the clock
/// the phases are timed by, for the weights too.
pub(super) fn now_us() -> u64 {
    START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// A frame's render phases start (the render thread, in
/// `frame_run_render_phases`).
pub(super) fn frame_start() {
    if on() {
        FRAME.fetch_add(1, Ordering::Relaxed);
    }
}

/// A phase run, timed by the caller with [`now_us`].
pub(super) fn record(number: Option<usize>, pid: u32, fn_rva: usize, start_us: u64, end_us: u64, moved: u8) {
    let Some(send) = SEND.get() else { return };
    let thread = THREAD.with(|t| {
        if t.get() == 0 {
            t.set(THREADS.fetch_add(1, Ordering::Relaxed).wrapping_add(1).max(1));
        }
        t.get()
    });
    let rec = Rec {
        frame: FRAME.load(Ordering::Relaxed),
        thread,
        number: number.map_or(u16::MAX, |n| n.min(u16::MAX as usize - 1) as u16),
        pid,
        fn_rva: fn_rva as u32,
        start_us,
        end_us,
        moved,
    };
    if send.send(rec).is_err() {
        ON.store(false, Ordering::Relaxed);
    }
}

/// Opens the file `LARP_SUBRENDER_GANTT` names and starts its writer.
/// Returns whether it is on.
pub(super) fn open() -> bool {
    let Some(path) = std::env::var_os("LARP_SUBRENDER_GANTT").filter(|p| !p.is_empty() && p != "0") else {
        return false;
    };
    let file = match std::fs::File::create(&path) {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!("subrender Gantt: {} not made: {e}; off", path.to_string_lossy());
            return false;
        }
    };
    let (send, recv) = mpsc::channel::<Rec>();
    let started = std::thread::Builder::new()
        .name("larp-subrender-gantt".to_owned())
        .spawn(move || write_all(std::io::BufWriter::with_capacity(1 << 16, file), recv));
    if let Err(e) = started {
        tracing::warn!("subrender Gantt: writer thread not started: {e}; off");
        return false;
    }
    let _ = START.get_or_init(std::time::Instant::now);
    let _ = SEND.set(send);
    ON.store(true, Ordering::Release);
    tracing::info!(
        "subrender Gantt: every render phase's start and end per recording thread to {} (LARP_SUBRENDER_GANTT)",
        path.to_string_lossy()
    );
    true
}

const HEADER: &str = "# T,frame,thread,task,pid,function,start_us,end_us,moved (moved: 1 at the batch's start, 2 at a pop)\n\
                      # F,frame,tasks,threads,start_us,end_us,span_us,busy_max_us,busy_min_us,imbalance_us,moved\n";

fn write_all(mut out: impl Write, recv: mpsc::Receiver<Rec>) {
    if out.write_all(HEADER.as_bytes()).is_err() {
        return;
    }
    let mut frame: Vec<Rec> = Vec::with_capacity(256);
    let mut current = 0u32;
    for rec in recv {
        if rec.frame != current && !frame.is_empty() && rec.frame > current {
            if writeln!(out, "{}", summary_line(current, &frame)).is_err() || out.flush().is_err() {
                return;
            }
            frame.clear();
        }
        if rec.frame >= current {
            current = rec.frame;
            frame.push(rec);
        }
        if writeln!(out, "{}", task_line(&rec)).is_err() {
            return;
        }
    }
}

fn task_line(r: &Rec) -> String {
    format!(
        "T,{},{},{},{},0x{:x},{},{},{}",
        r.frame,
        r.thread,
        if r.number == u16::MAX { -1 } else { i32::from(r.number) },
        r.pid,
        r.fn_rva,
        r.start_us,
        r.end_us,
        r.moved
    )
}

/// A frame's line: its tasks, threads, first start, last end, span, the
/// busiest and idlest thread's busy time, the spread of the threads' last
/// ends, and how many tasks were moved.
fn summary_line(frame: u32, recs: &[Rec]) -> String {
    let mut threads: Vec<(u8, u64, u64)> = Vec::new(); // (thread, busy, last end)
    for r in recs {
        let busy = r.end_us.saturating_sub(r.start_us);
        match threads.iter_mut().find(|t| t.0 == r.thread) {
            Some(t) => {
                t.1 += busy;
                t.2 = t.2.max(r.end_us);
            }
            None => threads.push((r.thread, busy, r.end_us)),
        }
    }
    let start = recs.iter().map(|r| r.start_us).min().unwrap_or(0);
    let end = recs.iter().map(|r| r.end_us).max().unwrap_or(0);
    let busy_max = threads.iter().map(|t| t.1).max().unwrap_or(0);
    let busy_min = threads.iter().map(|t| t.1).min().unwrap_or(0);
    let imbalance = end.saturating_sub(threads.iter().map(|t| t.2).min().unwrap_or(end));
    let moved = recs.iter().filter(|r| r.moved != 0).count();
    format!(
        "F,{frame},{},{},{start},{end},{},{busy_max},{busy_min},{imbalance},{moved}",
        recs.len(),
        threads.len(),
        end.saturating_sub(start)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(frame: u32, thread: u8, start_us: u64, end_us: u64, moved: u8) -> Rec {
        Rec { frame, thread, number: 3, pid: 78, fn_rva: 0x93cd10, start_us, end_us, moved }
    }

    #[test]
    fn a_frame_line_gives_the_threads_spread() {
        let recs = [rec(7, 1, 100, 400, 0), rec(7, 1, 400, 500, 0), rec(7, 2, 120, 1_100, 2), rec(7, 3, 130, 200, 1)];
        // Busy: 1 = 400, 2 = 980, 3 = 70; last ends 500, 1100, 200.
        assert_eq!(summary_line(7, &recs), "F,7,4,3,100,1100,1000,980,70,900,2");
        assert_eq!(task_line(&recs[2]), "T,7,2,3,78,0x93cd10,120,1100,2");
        let other = Rec { number: u16::MAX, ..recs[0] };
        assert!(task_line(&other).starts_with("T,7,1,-1,"));
    }

    #[test]
    fn the_writer_closes_each_frame_with_its_line() {
        let (send, recv) = mpsc::channel();
        for r in [rec(1, 1, 0, 10, 0), rec(1, 2, 0, 20, 0), rec(2, 1, 30, 40, 0), rec(1, 2, 20, 25, 0), rec(3, 1, 50, 60, 0)] {
            send.send(r).unwrap();
        }
        drop(send);
        let mut out = Vec::new();
        write_all(&mut out, recv);
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(lines.len(), 5 + 2, "{text}");
        assert_eq!(lines[2], "F,1,2,2,0,20,20,20,10,10,0");
        // A late task of frame 1 is written, not counted in frame 2's line.
        assert_eq!(lines.iter().filter(|l| l.starts_with("F,2,1,")).count(), 1, "{text}");
    }
}
