//! `LARP_PRESENT_FAST` (on by default; `=0` turns it off): the present's own
//! list ([`Host::execute_own`]) sent via the short path.
//!
//! Ported from larpcity/larp #1448 / dlih 1.4.1 (GPL-3.0-or-later): the
//! present's copy records only with plain D3D12 calls (presented texture,
//! planes, overlay, capture), holding none of the title's work (no steps,
//! refreshes, shader writes, read-backs, card copies or fills). Skipping
//! write-watch/texture/piece/tile prep for the present list lets the next
//! title submission handle them while keeping sweep, numbering, object sends,
//! heapfeed cut, queue ordering, signal, card zones, and flight tracking intact.

use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use super::{
    Flight, FlightTouch, Host, HostList, LATE_STATS, LINE_MOVED, Late, PreludeNotes, RELAY_MOVED, STARTED, Touch, fail,
    line, submitting, working,
};

/// Whether `LARP_PRESENT_FAST` is on (on by default; `0` or `off` disables); logged once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on_by_default("LARP_PRESENT_FAST");
        if on {
            tracing::info!("LARP_PRESENT_FAST (on by default, =0 disables): present's own list uses short submit path (#1448)");
        }
        on
    })
}

/// Whether `list` holds none of the title's work, so it may go the short way.
pub(super) fn eligible(list: &HostList) -> bool {
    let repeat = list.repeat();
    if repeat.again || repeat.syncs || list.released() {
        return false;
    }
    let quiet = {
        let d = list.deferred();
        d.copies.is_empty()
            && d.writes.is_empty()
            && d.backs.is_empty()
            && d.texture_backs.is_empty()
            && d.readbacks.is_empty()
            && d.readback_backs.is_empty()
            && d.open_uses.is_empty()
            && !d.ends_at_write
    };
    quiet
        && list.card_fills.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        && list.card_declared.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        && list.card_closed.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

impl Host {
    /// [`Host::execute_own`] for a list [`eligible`] says holds none of the title's work.
    pub(super) fn execute_own_fast(&self, list: &HostList) -> u64 {
        let queue = crate::queues::GRAPHICS;
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Begin);
        self.sweep(true);
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let was_working = working(true);
        submitting(1, 1);
        let number = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        let floor = self.title_ordered(queue, [0; 2]);
        crate::queues::submitted(queue);
        self.object_send(number);
        crate::shadow::preparing(number);
        let mut noted = PreludeNotes::default();
        let mut lists: Vec<Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList>> = Vec::with_capacity(2);
        if let Some(prelude) = list.prelude(&mut noted) {
            lists.push(Some(prelude));
        }
        crate::cardzones::layers_before(0, queue);
        list.layouts_submitted();
        lists.push(windows::core::Interface::cast(&list.list).ok());
        crate::hudless::submitted(list.take_hudless());
        crate::shadow::take_snapshots();
        self.sends_signal(&mut submitted, true);
        let touch = Box::new(Touch::of(&[list], None, &noted, submitted[queue]));
        self.graphics_lists(&touch, floor);
        let fence = crate::submitzones::host(|| {
            self.behind_copies(queue);
            self.send_lists(&mut submitted, queue, &lists)
        });
        self.card_sent(queue);
        let fence = match fence {
            Ok(fence) => fence,
            Err(e) => fail(format_args!("the present's copy could not be sent and followed by a signal ({e})")),
        };
        let layers = crate::cardzones::layers_sent(1, queue);
        let sent_at = crate::cardzones::sent_at();
        submitting(0, 0);
        working(was_working);
        {
            let mut line = line();
            line.lists += 1;
            line.line.push(Late::Run(Flight {
                number,
                queue,
                fence,
                lists: Vec::new(),
                order: Vec::new(),
                card: None,
                back: Vec::new(),
                closed: Vec::new(),
                backs: Vec::new(),
                touch: Some(FlightTouch::Ready(touch)),
                layers,
                sent_at,
            }));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }
}
