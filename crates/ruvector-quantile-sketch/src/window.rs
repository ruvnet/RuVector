//! Time-windowed summaries: a ring of per-window sketches.

use crate::QuantileSketch;

/// A ring of `W` sketches, one per fixed-width, epoch-aligned time window.
///
/// Window `e` covers `[e * width, (e + 1) * width)`. Inserting a value with
/// a timestamp in a newer window advances the ring and clears windows that
/// fall out of it; values older than the ring are counted as late and
/// dropped. [`Self::summary`] merges the newest `k` windows into one sketch,
/// so "p99 over the last five minutes" is a merge of five one-minute windows.
///
/// Because windows are aligned to the epoch rather than to the first value,
/// windowed sketches with the same width from different sources can be
/// merged window by window ([`Self::merge`]).
#[derive(Clone, Debug, PartialEq)]
pub struct WindowedSketch<const W: usize, const N: usize = { crate::DEFAULT_BINS }> {
    width: u64,
    head: Option<u64>,
    late: u64,
    slots: [QuantileSketch<N>; W],
}

impl<const W: usize, const N: usize> WindowedSketch<W, N> {
    /// A ring of `W` windows, each `width` time units wide (any unit, e.g.
    /// nanoseconds). Panics if `width` is zero or `W` is zero.
    pub fn new(width: u64) -> Self {
        assert!(width > 0, "window width must be positive");
        const { assert!(W > 0, "a WindowedSketch needs at least one window") };
        WindowedSketch {
            width,
            head: None,
            late: 0,
            slots: [QuantileSketch::new(); W],
        }
    }

    /// Window width.
    pub fn width(&self) -> u64 {
        self.width
    }

    /// Epoch number of the newest window, once any value or advance has
    /// been seen.
    pub fn head_epoch(&self) -> Option<u64> {
        self.head
    }

    /// Values dropped because their window had already left the ring.
    pub fn late(&self) -> u64 {
        self.late
    }

    /// Move the newest window to the one containing `t`, clearing windows
    /// that leave the ring. Times older than the head are ignored.
    pub fn advance_to(&mut self, t: u64) {
        self.advance_epoch(t / self.width);
    }

    fn advance_epoch(&mut self, epoch: u64) {
        match self.head {
            None => self.head = Some(epoch),
            Some(h) if epoch > h => {
                let steps = (epoch - h).min(W as u64);
                for k in 1..=steps {
                    let e = epoch - steps + k;
                    self.slots[(e % W as u64) as usize] = QuantileSketch::new();
                }
                self.head = Some(epoch);
            }
            Some(_) => {}
        }
    }

    fn slot_for_epoch(&self, epoch: u64) -> Option<usize> {
        let h = self.head?;
        (epoch <= h && h - epoch < W as u64).then_some((epoch % W as u64) as usize)
    }

    /// Insert `v` observed at time `t`. Returns false (and counts the value
    /// as late) if its window has already left the ring.
    pub fn insert(&mut self, t: u64, v: f64) -> bool {
        let epoch = t / self.width;
        self.advance_epoch(epoch);
        match self.slot_for_epoch(epoch) {
            Some(i) => {
                self.slots[i].insert(v);
                true
            }
            None => {
                self.late = self.late.saturating_add(1);
                false
            }
        }
    }

    /// The window `age` windows before the newest (0 = newest).
    pub fn window(&self, age: usize) -> Option<&QuantileSketch<N>> {
        let h = self.head?;
        if age >= W || (age as u64) > h {
            return None;
        }
        self.slot_for_epoch(h - age as u64).map(|i| &self.slots[i])
    }

    /// Merge of the newest `k` windows (all of them if `k >= W`).
    pub fn summary(&self, k: usize) -> QuantileSketch<N> {
        let mut s = QuantileSketch::new();
        for age in 0..k.min(W) {
            if let Some(w) = self.window(age) {
                s.merge(w);
            }
        }
        s
    }

    /// Merge another ring with the same width window by window. The result
    /// keeps the newer head; windows of `other` older than the ring are
    /// counted as late. Panics if the widths differ.
    pub fn merge(&mut self, other: &Self) {
        assert_eq!(self.width, other.width, "window widths differ");
        self.late = self.late.saturating_add(other.late);
        let Some(oh) = other.head else { return };
        self.advance_epoch(oh);
        for age in 0..W.min(oh as usize + 1) {
            let epoch = oh - age as u64;
            let src = &other.slots[(epoch % W as u64) as usize];
            match self.slot_for_epoch(epoch) {
                Some(i) => self.slots[i].merge(src),
                None => self.late = self.late.saturating_add(src.total()),
            }
        }
    }
}
