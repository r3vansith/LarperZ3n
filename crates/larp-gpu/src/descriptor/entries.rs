//! The entries of the views' table (`super::Views`): each entry's view and
//! generation, in pages of [`PAGE`] entries.
//!
//! Before 1.3 the entries were one vector that doubled as it grew and never
//! shrank: in 1.2 (N12-memfix-long), when views of placed memory became
//! entries, it reached 16 million entries, one block of 2.2 GB in the
//! layer's own heap, kept for the run. Here no block is bigger than a page
//! (some 0.5 MB), and with `LARP_VIEWS_TABLE_TRIM` (on by default) a page
//! whose entries are all free is given back: its views' storage goes, and
//! only the generation its entries start from when made again stays.
//!
//! A free entry is taken again lowest first, so the views alive gather in
//! the first pages and the last ones empty out.
//!
//! **Spares (1.3.1).** In 1.3 a page went back the moment its last entry was
//! freed and was made again (half a megabyte allocated and filled) the next
//! time an entry past the full ones was needed: a table whose views alive
//! hover at a page's edge made and gave back that page over and over. Now
//! the pages of the first [`keep`] entries (16,384 by default) stay made,
//! and of the pages past them the last [`spare`] emptied (4 by default) are
//! held empty, made already; an older empty one goes back, as do all the
//! spares when the memory watch trims (`give_back_spares`). An entry of a
//! page held empty moved its generation on when it was freed, so no record
//! names what it holds next, as with a page made again.
//!
//! **Generations.** A record names an entry by its index and generation; a
//! record whose generation is not the entry's names no view. Freeing an
//! entry moves its generation on (as before). A page given back keeps one
//! number: the highest generation its entries have had, all of them already
//! moved on past every record made of them. Made again, each of its entries
//! starts there, so no record made before can name what the entry holds
//! next.
//!
//! **Free entries** are found by bits: one per entry of a made page, one per
//! page that has a free entry (all of a page given back are free), so the
//! lowest is found in a few words, where 1.3's ordered set took a tree walk
//! and a node for every free entry.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{GENERATIONS, View};

/// Entries in a page.
pub(super) const PAGE: usize = 1 << 12;
/// Words of a page's bits of free entries, and of the bits that say which
/// of those words has one.
const WORDS: usize = PAGE / 64;
const SUMMARY: usize = WORDS.div_ceil(64);

/// Whether `LARP_VIEWS_TABLE_TRIM` is on (on by default, read once):
/// pages of free entries are given back, views without a resource are aged
/// out past `LARP_OWNERLESS_VIEWS` (1,048,576 when unset) unless used since
/// they were last looked at, and a released view's other resource forgets
/// its entry. `=0`: the table keeps every entry it ever had, as in 1.2.
pub(crate) fn trim() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on_by_default("LARP_VIEWS_TABLE_TRIM");
        tracing::info!(on, "views' table: pages of free entries given back, views without a resource aged out (LARP_VIEWS_TABLE_TRIM, on by default (=0 turns it off))");
        on
    })
}

/// A number from the environment, read once by the caller.
fn env_count(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// Empty pages held made past the kept ones (`LARP_VIEWS_TABLE_SPARE`,
/// default 4; 0: given back the moment they empty, as in 1.3).
pub(crate) fn spare() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let n = env_count("LARP_VIEWS_TABLE_SPARE", 4);
        tracing::info!(n, "views' table: empty pages held made (LARP_VIEWS_TABLE_SPARE, default 4; 0: given back at once, as in 1.3)");
        n
    })
}

/// The first entries whose pages are never given back
/// (`LARP_VIEWS_TABLE_KEEP`, default 16,384; 0: none, as in 1.3).
pub(crate) fn keep() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let n = env_count("LARP_VIEWS_TABLE_KEEP", 1 << 14);
        tracing::info!(n, "views' table: first entries whose pages stay (LARP_VIEWS_TABLE_KEEP, default 16384; 0: none, as in 1.3)");
        n
    })
}

/// The generation after `g` (below the kind bits, never 0).
pub(super) fn next_generation(g: u32) -> u32 {
    ((g + 1) & GENERATIONS).max(1)
}

struct Slot {
    /// None: the entry is free.
    view: Option<View>,
    generation: u32,
    /// Asked for (its view read through a record, or written by the title
    /// again) since its last look ([`Entries::take_used`]).
    used: bool,
}

/// A page's free entries: bit `k % 64` of word `k / 64` for entry `k`, and
/// bit `w % 64` of `summary[w / 64]` while word `w` has one.
struct Free {
    summary: [u64; SUMMARY],
    words: [u64; WORDS],
}

impl Free {
    fn none() -> Box<Free> {
        Box::new(Free { summary: [0; SUMMARY], words: [0; WORDS] })
    }

    /// The first `n` entries free (a page made again).
    fn first(n: usize) -> Box<Free> {
        let mut free = Free::none();
        for w in 0..n.div_ceil(64) {
            let bits = n - w * 64;
            free.words[w] = if bits >= 64 { u64::MAX } else { (1 << bits) - 1 };
            free.summary[w / 64] |= 1 << (w % 64);
        }
        free
    }

    fn set(&mut self, k: usize) {
        let w = k / 64;
        self.words[w] |= 1 << (k % 64);
        self.summary[w / 64] |= 1 << (w % 64);
    }

    /// Takes the lowest free entry.
    fn take_lowest(&mut self) -> Option<usize> {
        let s = self.summary.iter().position(|&s| s != 0)?;
        let w = s * 64 + self.summary[s].trailing_zeros() as usize;
        let k = w * 64 + self.words[w].trailing_zeros() as usize;
        self.words[w] &= self.words[w] - 1;
        if self.words[w] == 0 {
            self.summary[s] &= !(1 << (w % 64));
        }
        Some(k)
    }

    fn is_empty(&self) -> bool {
        self.summary.iter().all(|&s| s == 0)
    }
}

enum Page {
    Made {
        slots: Box<[Slot; PAGE]>,
        free: Box<Free>,
        /// Entries holding a view.
        live: u32,
        /// The highest generation an entry of the page has had.
        top: u32,
        /// Empty and in [`Entries::emptied`].
        held: bool,
    },
    /// All its entries free and their storage given back: the generation
    /// they start from when the page is made again.
    Given(u32),
}

/// Since the start: entries freed as the resource their view named was
/// released, views without a resource aged out, of those looked at a second
/// time because they had been used, pages given back, pages made again.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(super) const FREED_WITH_RESOURCE: usize = 0;
pub(super) const AGED_OUT: usize = 1;
pub(super) const KEPT_AS_USED: usize = 2;
const PAGES_GIVEN: usize = 3;
const PAGES_REMADE: usize = 4;

pub(super) fn count(what: usize) {
    COUNTS[what].fetch_add(1, Relaxed);
}

/// [`COUNTS`], in their order.
#[allow(dead_code)]
pub(crate) fn counts() -> [u64; 5] {
    std::array::from_fn(|i| COUNTS[i].load(Relaxed))
}

/// The bytes of a page's entries.
#[allow(dead_code)]
pub(crate) fn page_bytes() -> u64 {
    (PAGE * size_of::<Slot>() + size_of::<Free>()) as u64
}

pub(super) struct Entries {
    pages: Vec<Page>,
    /// Entries ever made (the next new one's index).
    len: u32,
    /// Bit `p % 64` of word `p / 64`: page `p` has a free entry.
    with_free: Vec<u64>,
    /// No word of `with_free` below this one has a bit set.
    low: usize,
    free_len: usize,
    /// Pages held empty (made, past the kept ones), the oldest emptied
    /// first; one made again since stays here until it comes to the front.
    emptied: VecDeque<u32>,
    /// Whether pages of free entries are given back, how many are held
    /// empty, and the entries whose pages stay (tests; else [`trim`],
    /// [`spare`] and [`keep`]).
    give_back: Option<bool>,
    spare: Option<usize>,
    keep: Option<usize>,
}

impl Entries {
    pub(super) const fn new() -> Self {
        Entries {
            pages: Vec::new(),
            len: 0,
            with_free: Vec::new(),
            low: 0,
            free_len: 0,
            emptied: VecDeque::new(),
            give_back: None,
            spare: None,
            keep: None,
        }
    }

    /// Entries whose pages are given back as `give_back` says, the moment
    /// they empty (as in 1.3), not as [`trim`] does (tests).
    #[cfg(test)]
    pub(super) fn with_give_back(give_back: bool) -> Self {
        Entries { give_back: Some(give_back), spare: Some(0), keep: Some(0), ..Self::new() }
    }

    /// Pages given back past `keep` entries and `spare` pages held empty (tests).
    #[cfg(test)]
    pub(super) fn with_spare(spare: usize, keep: usize) -> Self {
        Entries { give_back: Some(true), spare: Some(spare), keep: Some(keep), ..Self::new() }
    }

    fn gives_back(&self) -> bool {
        self.give_back.unwrap_or_else(trim)
    }

    /// Entries ever made.
    #[allow(dead_code)]
    pub(super) fn len(&self) -> u32 {
        self.len
    }

    /// Entries free for reuse.
    #[allow(dead_code)]
    pub(super) fn free_len(&self) -> usize {
        self.free_len
    }

    /// Pages whose entries are held.
    #[allow(dead_code)]
    pub(super) fn pages_held(&self) -> usize {
        self.pages.iter().filter(|p| matches!(p, Page::Made { .. })).count()
    }

    fn slot(&self, i: u32) -> Option<&Slot> {
        if i >= self.len {
            return None;
        }
        match self.pages.get(i as usize / PAGE)? {
            Page::Made { slots, .. } => Some(&slots[i as usize % PAGE]),
            Page::Given(_) => None,
        }
    }

    fn slot_mut(&mut self, i: u32) -> Option<&mut Slot> {
        if i >= self.len {
            return None;
        }
        match self.pages.get_mut(i as usize / PAGE)? {
            Page::Made { slots, .. } => Some(&mut slots[i as usize % PAGE]),
            Page::Given(_) => None,
        }
    }

    /// The view entry `i` holds and its generation; none for a free entry.
    pub(super) fn get(&self, i: u32) -> Option<(&View, u32)> {
        let slot = self.slot(i)?;
        Some((slot.view.as_ref()?, slot.generation))
    }

    /// The generation of entry `i`, free or not.
    #[cfg(test)]
    pub(super) fn generation(&self, i: u32) -> Option<u32> {
        if i >= self.len {
            return None;
        }
        match self.pages.get(i as usize / PAGE)? {
            Page::Made { slots, .. } => Some(slots[i as usize % PAGE].generation),
            &Page::Given(start) => Some(start),
        }
    }

    /// Every entry's generation, by index (`super::keptsweep`).
    #[allow(dead_code)]
    pub(super) fn generations(&self) -> Vec<u32> {
        let len = self.len as usize;
        let mut all = Vec::with_capacity(len);
        for (p, page) in self.pages.iter().enumerate() {
            let n = (len - p * PAGE).min(PAGE);
            match page {
                Page::Made { slots, .. } => all.extend(slots[..n].iter().map(|s| s.generation)),
                &Page::Given(start) => all.extend(std::iter::repeat_n(start, n)),
            }
        }
        all
    }

    /// Notes entry `i` used if it holds the view of `generation`.
    #[cfg(test)]
    pub(super) fn touch(&mut self, i: u32, generation: u32) {
        if let Some(slot) = self.slot_mut(i)
            && slot.generation == generation
            && slot.view.is_some()
        {
            slot.used = true;
        }
    }

    /// The view of entry `i` if it holds the view of `generation`, noted
    /// used (a record read: `super::view_at`).
    pub(super) fn read(&mut self, i: u32, generation: u32) -> Option<View> {
        // (No look at `len`: an entry of a made page past the last one made
        // holds no view.)
        let Page::Made { slots, .. } = self.pages.get_mut(i as usize / PAGE)? else {
            return None;
        };
        let slot = &mut slots[i as usize % PAGE];
        if slot.generation != generation {
            return None;
        }
        let view = slot.view.clone()?;
        if !slot.used {
            slot.used = true;
        }
        Some(view)
    }

    /// Notes entry `i`, which holds a view (the index says so), used: its
    /// generation (the title writing the view again).
    pub(super) fn written_again(&mut self, i: u32) -> u32 {
        match self.slot_mut(i) {
            Some(slot) if slot.view.is_some() => {
                if !slot.used {
                    slot.used = true;
                }
                slot.generation
            }
            _ => 0,
        }
    }

    /// Whether entry `i` holds the view of `generation` and was used since
    /// the last look; the look clears it.
    pub(super) fn take_used(&mut self, i: u32, generation: u32) -> bool {
        match self.slot_mut(i) {
            Some(slot) if slot.generation == generation && slot.view.is_some() => std::mem::take(&mut slot.used),
            _ => false,
        }
    }

    fn made(start: u32, free: Box<Free>) -> Page {
        Page::Made {
            slots: (0..PAGE)
                .map(|_| Slot { view: None, generation: start, used: false })
                .collect::<Box<[Slot]>>()
                .try_into()
                .unwrap_or_else(|_| unreachable!("a page's entries")),
            free,
            live: 0,
            top: start,
            held: false,
        }
    }

    /// Takes the lowest free entry, making its page again if it was given back.
    fn take_free(&mut self) -> Option<u32> {
        while let Some(&bits) = self.with_free.get(self.low) {
            if bits == 0 {
                self.low += 1;
                continue;
            }
            let p = self.low * 64 + bits.trailing_zeros() as usize;
            if let Page::Given(start) = self.pages[p] {
                count(PAGES_REMADE);
                // Every entry of it made so far is free.
                self.pages[p] = Self::made(start, Free::first((self.len as usize - p * PAGE).min(PAGE)));
            }
            let Page::Made { free, .. } = &mut self.pages[p] else { unreachable!("made above") };
            let k = free.take_lowest().expect("a page with a free entry");
            if free.is_empty() {
                self.with_free[p / 64] &= !(1 << (p % 64));
            }
            self.free_len -= 1;
            return Some((p * PAGE + k) as u32);
        }
        None
    }

    /// Puts `view` in the lowest free entry, or a new one: its index and
    /// generation.
    pub(super) fn add(&mut self, view: View) -> (u32, u32) {
        let i = match self.take_free() {
            Some(i) => i,
            None => {
                let i = self.len;
                if i as usize / PAGE == self.pages.len() {
                    self.pages.push(Self::made(1, Free::none()));
                    if self.with_free.len() * 64 < self.pages.len() {
                        self.with_free.push(0);
                    }
                }
                self.len += 1;
                i
            }
        };
        let Page::Made { slots, live, .. } = &mut self.pages[i as usize / PAGE] else {
            unreachable!("a page with entries free or past the last is made")
        };
        let slot = &mut slots[i as usize % PAGE];
        debug_assert!(slot.view.is_none(), "entry {i} taken twice");
        slot.view = Some(view);
        // Made because the title wrote it: in use.
        slot.used = true;
        *live += 1;
        (i, slot.generation)
    }

    /// Frees entry `i` if it holds a view: its generation moves on and its
    /// view goes; once none of its page's entries holds one, the page is
    /// given back (with [`trim`]), past the kept entries and the spares.
    /// The view it held.
    pub(super) fn remove(&mut self, i: u32) -> Option<View> {
        if i >= self.len {
            return None;
        }
        let p = i as usize / PAGE;
        let Some(Page::Made { slots, free, live, top, held }) = self.pages.get_mut(p) else {
            return None;
        };
        let k = i as usize % PAGE;
        let slot = &mut slots[k];
        let view = slot.view.take()?;
        slot.generation = next_generation(slot.generation);
        *top = (*top).max(slot.generation);
        slot.used = false;
        *live -= 1;
        free.set(k);
        let emptied = *live == 0 && !*held;
        self.with_free[p / 64] |= 1 << (p % 64);
        self.low = self.low.min(p / 64);
        self.free_len += 1;
        if emptied && self.gives_back() && p >= self.keep.unwrap_or_else(keep).div_ceil(PAGE) {
            let spare = self.spare.unwrap_or_else(spare);
            if spare == 0 {
                self.give_back_page(p);
            } else {
                if let Page::Made { held, .. } = &mut self.pages[p] {
                    *held = true;
                }
                self.emptied.push_back(p as u32);
                while self.emptied.len() > spare {
                    let q = self.emptied.pop_front().expect("longer than spare");
                    self.give_back_page(q as usize);
                }
            }
        }
        Some(view)
    }

    /// Gives page `p` back if none of its entries holds a view.
    fn give_back_page(&mut self, p: usize) {
        if let Page::Made { live, top, held, .. } = &mut self.pages[p] {
            *held = false;
            if *live == 0 {
                // Every generation has moved past the records made of it.
                self.pages[p] = Page::Given(*top);
                count(PAGES_GIVEN);
            }
        }
    }

    /// Gives back every page held empty (the memory watch's trim).
    #[allow(dead_code)]
    pub(super) fn give_back_spares(&mut self) -> usize {
        let before = self.pages_held();
        while let Some(p) = self.emptied.pop_front() {
            self.give_back_page(p as usize);
        }
        before - self.pages_held()
    }

    /// The bytes held for the entries (pages, the list of pages, the bits
    /// of free entries, an estimate).
    #[allow(dead_code)]
    pub(super) fn bytes(&self) -> u64 {
        self.pages_held() as u64 * page_bytes()
            + (self.pages.capacity() * size_of::<Page>()) as u64
            + (self.with_free.capacity() * 8) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(n: u64) -> View {
        View::Constant(n << 50, 256)
    }

    #[test]
    fn a_freed_entry_names_no_view_and_is_taken_again_lowest_first() {
        let mut e = Entries::with_give_back(true);
        let (a, ga) = e.add(view(1));
        let (b, _) = e.add(view(2));
        let (c, _) = e.add(view(3));
        assert_eq!((a, b, c, ga), (0, 1, 2, 1));
        assert_eq!(e.remove(c), Some(view(3)));
        assert_eq!(e.remove(a), Some(view(1)));
        assert_eq!(e.remove(a), None, "freed once");
        assert!(e.get(a).is_none());
        assert_eq!(e.free_len(), 2);
        // The lowest free entry first, at a generation no record of its last view has.
        let (again, g) = e.add(view(4));
        assert_eq!(again, a);
        assert_ne!(g, ga);
        assert_eq!(e.get(a), Some((&view(4), g)));
    }

    #[test]
    fn a_page_of_free_entries_is_given_back_and_made_again_past_its_generations() {
        let mut e = Entries::with_give_back(true);
        let made: Vec<(u32, u32)> = (0..PAGE as u64 + 3).map(|n| e.add(view(n))).collect();
        assert_eq!(e.pages_held(), 2);
        // Free the first page's entries, one of them twice over.
        let (first, g_first) = made[0];
        e.remove(first);
        let (again, _) = e.add(view(9999));
        assert_eq!(again, first);
        for &(i, _) in &made[..PAGE] {
            e.remove(i);
        }
        assert_eq!(e.pages_held(), 1, "the first page went");
        assert!(e.bytes() < 2 * page_bytes());
        assert_eq!(e.len(), PAGE as u32 + 3);
        // No entry of it names a view; every generation moved past the records.
        for &(i, g) in &made[..PAGE] {
            assert!(e.get(i).is_none());
            assert_ne!(e.generation(i), Some(g));
        }
        // Made again on its next use, past every generation it had.
        let (i, g) = e.add(view(7));
        assert_eq!(i, 0);
        assert!(g > g_first + 1, "past the generation of the entry freed twice");
        assert_eq!(e.get(i), Some((&view(7), g)));
        assert_eq!(e.pages_held(), 2);
        // The second page's entries stand.
        assert_eq!(e.get(made[PAGE].0), Some((&view(PAGE as u64), 1)));
    }

    #[test]
    fn without_give_back_pages_stay() {
        let mut e = Entries::with_give_back(false);
        let (i, _) = e.add(view(1));
        e.remove(i);
        assert_eq!(e.pages_held(), 1);
        assert!(e.get(i).is_none());
    }

    #[test]
    fn no_block_grows_past_a_page() {
        let mut e = Entries::with_give_back(true);
        for n in 0..(PAGE as u64 * 5) {
            e.add(view(n));
        }
        assert_eq!(e.pages_held(), 5);
        // Entries live in pages of their own; the table holds pointers to them.
        assert!(page_bytes() < 16 << 20);
        assert!(e.pages.capacity() * size_of::<Page>() < 4096);
    }

    #[test]
    fn used_is_told_once_and_only_for_the_live_generation() {
        let mut e = Entries::with_give_back(true);
        let (i, g) = e.add(view(1));
        // Made counts as used.
        assert!(e.take_used(i, g));
        assert!(!e.take_used(i, g));
        e.touch(i, g);
        e.touch(i, g + 1);
        assert!(e.take_used(i, g));
        assert!(!e.take_used(i, g));
        // A read of the live generation marks it; of another, not.
        assert_eq!(e.read(i, g + 1), None);
        assert!(!e.take_used(i, g));
        assert_eq!(e.read(i, g), Some(view(1)));
        assert!(e.take_used(i, g));
        assert_eq!(e.written_again(i), g);
        assert!(e.take_used(i, g));
        e.touch(i, g);
        e.remove(i);
        assert!(!e.take_used(i, g));
        assert_eq!(e.read(i, g), None);
    }

    #[test]
    fn spare_pages_are_held_empty_and_the_oldest_past_them_goes() {
        // Two spares, no kept entries.
        let mut e = Entries::with_spare(2, 0);
        let pages = 5;
        let made: Vec<(u32, u32)> = (0..(PAGE * pages) as u64).map(|n| e.add(view(n))).collect();
        assert_eq!(e.pages_held(), pages);
        let gives = counts()[PAGES_GIVEN];
        // Empty the last three pages, the highest first.
        for &(i, _) in made[PAGE * 2..].iter().rev() {
            e.remove(i);
        }
        // The first two emptied (pages 4 and 3) are held; page 2 pushed out page 4.
        assert_eq!(e.pages_held(), 4);
        assert!(counts()[PAGES_GIVEN] > gives);
        assert!(matches!(e.pages[4], Page::Given(_)));
        assert!(matches!(e.pages[3], Page::Made { .. }) && matches!(e.pages[2], Page::Made { .. }));
        // No entry of them names its old view.
        for &(i, g) in &made[PAGE * 2..] {
            assert!(e.get(i).is_none());
            assert_eq!(e.read(i, g), None);
            assert_ne!(e.generation(i), Some(g));
        }
        // Taken again lowest first, from a page held: made already.
        let (i, g) = e.add(view(1 << 20));
        assert_eq!(i as usize, PAGE * 2);
        assert_ne!(g, made[PAGE * 2].1);
        assert_eq!(e.get(i), Some((&view(1 << 20), g)));
        assert_eq!(e.pages_held(), 4);
        // The memory watch's trim gives back the spare still empty (page 3).
        assert_eq!(e.give_back_spares(), 1);
        assert_eq!(e.pages_held(), 3);
        assert!(matches!(e.pages[3], Page::Given(_)));
    }

    #[test]
    fn a_page_at_the_edge_is_held_not_made_again() {
        let mut e = Entries::with_spare(1, 0);
        for n in 0..PAGE as u64 {
            e.add(view(n));
        }
        let mut last = None;
        for n in 0..100 {
            let (i, g) = e.add(view(PAGE as u64 + n));
            assert_eq!(i as usize, PAGE);
            if let Some(old) = last {
                assert_ne!(g, old, "a new generation each time");
                assert_eq!(e.read(i, old), None);
            }
            e.remove(i);
            last = Some(g);
        }
        assert_eq!(e.pages_held(), 2, "the edge page held empty");
        assert!(matches!(e.pages[1], Page::Made { live: 0, held: true, .. }));
    }

    #[test]
    fn kept_entries_pages_stay() {
        let mut e = Entries::with_spare(0, PAGE * 2);
        let made: Vec<(u32, u32)> = (0..(PAGE * 3) as u64).map(|n| e.add(view(n))).collect();
        for &(i, _) in &made {
            e.remove(i);
        }
        // The first two pages stay; the third went at once (no spares).
        assert_eq!(e.pages_held(), 2);
        for &(i, g) in &made {
            assert_eq!(e.read(i, g), None);
        }
        assert_eq!(e.free_len(), PAGE * 3);
    }

    #[test]
    fn lowest_first_holds_across_pages_and_given_pages() {
        let mut e = Entries::with_give_back(true);
        let made: Vec<(u32, u32)> = (0..(PAGE * 3) as u64).map(|n| e.add(view(n))).collect();
        // Free a whole page (given back), then two entries above and below it.
        for &(i, _) in &made[PAGE..PAGE * 2] {
            e.remove(i);
        }
        e.remove(made[PAGE * 2 + 7].0);
        e.remove(made[5].0);
        assert_eq!(e.free_len(), PAGE + 2);
        let taken: Vec<u32> = (0..4).map(|n| e.add(view(1000 + n)).0).collect();
        assert_eq!(taken, vec![5, PAGE as u32, PAGE as u32 + 1, PAGE as u32 + 2]);
        // Past the free ones, new entries at the end.
        for n in 0..PAGE as u64 - 2 {
            e.add(view(2000 + n));
        }
        assert_eq!(e.free_len(), 0);
        assert_eq!(e.add(view(9)).0, (PAGE * 3) as u32);
    }
}
