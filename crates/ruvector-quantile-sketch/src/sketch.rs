//! The fixed-size log-bucket sketch.

/// Default number of buckets.
pub const DEFAULT_BINS: usize = 64;

/// Bound on `|estimate - v| / v` for a value `v` in an exact (not collapsed)
/// bucket, when the estimate is the bucket midpoint and `v` is a normal f64.
pub const MAX_RELATIVE_ERROR: f64 = 1.0 / 64.0;

/// Bucket index of a finite `v > 0`: `e * 32 + m` from the exponent and the
/// top 5 mantissa bits. Monotone in `v`.
#[inline]
pub fn bin_index(v: f64) -> u16 {
    (v.to_bits() >> 47) as u16
}

/// Bounds `[lo, hi)` of bucket `ix`. The highest bucket's `hi` is infinity.
#[inline]
pub fn bin_bounds(ix: u16) -> (f64, f64) {
    let lo = f64::from_bits((ix as u64) << 47);
    let hi = f64::from_bits((ix as u64 + 1) << 47);
    (lo, hi)
}

/// Fixed-size mergeable quantile sketch with at most `N` buckets.
///
/// See the crate documentation for the bucket scheme and the collapsing
/// policy. `N` must be at least 2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantileSketch<const N: usize = DEFAULT_BINS> {
    zero: u64,
    negative: u64,
    nonfinite: u64,
    collapsed: bool,
    len: usize,
    min: f64,
    max: f64,
    index: [u16; N],
    count: [u64; N],
}

impl<const N: usize> Default for QuantileSketch<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> QuantileSketch<N> {
    /// An empty sketch.
    pub const fn new() -> Self {
        const { assert!(N >= 2, "a QuantileSketch needs at least 2 buckets") };
        QuantileSketch {
            zero: 0,
            negative: 0,
            nonfinite: 0,
            collapsed: false,
            len: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            index: [0; N],
            count: [0; N],
        }
    }

    /// Insert one value.
    #[inline]
    pub fn insert(&mut self, v: f64) {
        self.insert_n(v, 1);
    }

    /// Insert `n` copies of a value.
    pub fn insert_n(&mut self, v: f64, n: u64) {
        if n == 0 {
            return;
        }
        if !v.is_finite() {
            self.nonfinite = self.nonfinite.saturating_add(n);
        } else if v == 0.0 {
            self.zero = self.zero.saturating_add(n);
        } else if v < 0.0 {
            self.negative = self.negative.saturating_add(n);
        } else {
            self.min = self.min.min(v);
            self.max = self.max.max(v);
            self.add_bin(bin_index(v), n);
        }
    }

    /// Add `c` to bucket `ix`, collapsing the two lowest buckets if `N + 1`
    /// would result. Keeps the state equal to the canonical form of the
    /// multiset (see the crate documentation).
    fn add_bin(&mut self, ix: u16, c: u64) {
        let n = self.len;
        let pos = self.index[..n].partition_point(|&x| x < ix);
        if pos < n && self.index[pos] == ix {
            self.count[pos] = self.count[pos].saturating_add(c);
            return;
        }
        if n < N {
            self.index.copy_within(pos..n, pos + 1);
            self.count.copy_within(pos..n, pos + 1);
            self.index[pos] = ix;
            self.count[pos] = c;
            self.len += 1;
            return;
        }
        // N + 1 buckets would result: the two lowest merge at the lower index.
        self.collapsed = true;
        match pos {
            // The new bucket is the lowest; old bucket 0 joins it.
            0 => {
                self.index[0] = ix;
                self.count[0] = self.count[0].saturating_add(c);
            }
            // The lowest two are old bucket 0 and the new one.
            1 => self.count[0] = self.count[0].saturating_add(c),
            // The lowest two are old buckets 0 and 1; the new one lands at pos - 1.
            _ => {
                self.count[0] = self.count[0].saturating_add(self.count[1]);
                self.index.copy_within(2..pos, 1);
                self.count.copy_within(2..pos, 1);
                self.index[pos - 1] = ix;
                self.count[pos - 1] = c;
            }
        }
    }

    /// Merge `other` into `self`. Commutative and associative: the result
    /// equals inserting every value of both sketches into one sketch.
    pub fn merge(&mut self, other: &Self) {
        self.zero = self.zero.saturating_add(other.zero);
        self.negative = self.negative.saturating_add(other.negative);
        self.nonfinite = self.nonfinite.saturating_add(other.nonfinite);
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
        self.collapsed |= other.collapsed;
        for (ix, c) in other.bins() {
            self.add_bin(ix, c);
        }
    }

    /// `a` merged with `b`, leaving both unchanged.
    pub fn merged(a: &Self, b: &Self) -> Self {
        let mut m = *a;
        m.merge(b);
        m
    }

    /// Build from parts (for decoders). Buckets must be sorted by index,
    /// unique, at most `N`, with non-zero counts; `min`/`max` must bound the
    /// buckets. Returns `None` otherwise.
    pub fn from_parts(
        zero: u64,
        negative: u64,
        nonfinite: u64,
        collapsed: bool,
        min_max: Option<(f64, f64)>,
        bins: &[(u16, u64)],
    ) -> Option<Self> {
        if bins.len() > N
            || bins.windows(2).any(|w| w[0].0 >= w[1].0)
            || bins.iter().any(|b| b.1 == 0)
            || (collapsed && bins.len() < N)
        {
            return None;
        }
        let mut s = Self {
            zero,
            negative,
            nonfinite,
            collapsed,
            ..Self::new()
        };
        match (min_max, bins.first(), bins.last()) {
            (None, None, None) => {}
            (Some((lo, hi)), Some(first), Some(last)) => {
                if !(lo > 0.0 && lo <= hi && hi.is_finite())
                    || bin_index(lo) != first.0
                    || bin_index(hi) != last.0
                {
                    return None;
                }
                s.min = lo;
                s.max = hi;
            }
            _ => return None,
        }
        for (i, &(ix, c)) in bins.iter().enumerate() {
            s.index[i] = ix;
            s.count[i] = c;
        }
        s.len = bins.len();
        Some(s)
    }

    /// Buckets in use.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// True if no value has been binned (zero, negative and non-finite
    /// counters may still be non-zero).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Buckets as `(index, count)`, sorted by index.
    pub fn bins(&self) -> impl Iterator<Item = (u16, u64)> + '_ {
        self.index[..self.len]
            .iter()
            .copied()
            .zip(self.count[..self.len].iter().copied())
    }

    /// True if more than `N` distinct buckets were needed, so the lowest
    /// bucket aggregates several.
    pub fn is_collapsed(&self) -> bool {
        self.collapsed
    }

    /// Number of zeros inserted.
    pub fn zero_count(&self) -> u64 {
        self.zero
    }

    /// Number of negative values inserted (counted, not binned).
    pub fn negative_count(&self) -> u64 {
        self.negative
    }

    /// Number of NaN and infinite values inserted (counted, not binned).
    pub fn nonfinite_count(&self) -> u64 {
        self.nonfinite
    }

    /// Smallest positive value inserted.
    pub fn min_positive(&self) -> Option<f64> {
        (self.len > 0).then_some(self.min)
    }

    /// Largest positive value inserted.
    pub fn max(&self) -> Option<f64> {
        (self.len > 0).then_some(self.max)
    }

    /// Number of values the quantiles range over: zeros and positive values.
    pub fn count(&self) -> u64 {
        self.bins().fold(self.zero, |t, (_, c)| t.saturating_add(c))
    }

    /// Every value inserted, including negative and non-finite ones.
    pub fn total(&self) -> u64 {
        self.count()
            .saturating_add(self.negative)
            .saturating_add(self.nonfinite)
    }

    /// Locate the value of rank `floor(q * (count - 1))` (0-based, ascending):
    /// `None` if empty, `Some(None)` for a zero, else the bucket position.
    fn locate(&self, q: f64) -> Option<Option<usize>> {
        let n = self.count();
        if n == 0 || q.is_nan() {
            return None;
        }
        let q = q.clamp(0.0, 1.0);
        let rank = ((n - 1) as f64 * q) as u64;
        if rank < self.zero {
            return Some(None);
        }
        let mut seen = self.zero;
        for (i, (_, c)) in self.bins().enumerate() {
            seen = seen.saturating_add(c);
            if rank < seen {
                return Some(Some(i));
            }
        }
        Some(Some(self.len - 1))
    }

    /// Estimate of the `q`-quantile (`0 <= q <= 1`) of zero and the positive
    /// values: the value of rank `floor(q * (count - 1))`, estimated by its
    /// bucket midpoint clamped to the observed `[min, max]`. Within
    /// [`MAX_RELATIVE_ERROR`] of the exact order statistic unless it falls in
    /// a collapsed lowest bucket (see [`Self::quantile_bounds`]).
    pub fn quantile(&self, q: f64) -> Option<f64> {
        Some(match self.locate(q)? {
            None => 0.0,
            Some(i) => {
                let (lo, hi) = bin_bounds(self.index[i]);
                (lo + (hi - lo) / 2.0).clamp(self.min, self.max)
            }
        })
    }

    /// Guaranteed interval `[lo, hi]` containing the exact `q`-quantile.
    /// For a collapsed lowest bucket the interval runs from the smallest
    /// value to the start of the next bucket.
    pub fn quantile_bounds(&self, q: f64) -> Option<(f64, f64)> {
        Some(match self.locate(q)? {
            None => (0.0, 0.0),
            Some(i) => {
                let (lo, hi) = bin_bounds(self.index[i]);
                let hi = if i == 0 && self.collapsed {
                    bin_bounds(self.index[1]).0
                } else {
                    hi
                };
                (lo.max(self.min), hi.min(self.max))
            }
        })
    }

    /// Structural invariant: at most `N` buckets, strictly increasing
    /// indices, non-zero counts, collapsed only when full.
    pub fn is_valid(&self) -> bool {
        self.len <= N
            && self.index[..self.len].windows(2).all(|w| w[0] < w[1])
            && self.count[..self.len].iter().all(|&c| c > 0)
            && (!self.collapsed || self.len == N)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bin_index_uses_top_mantissa_bits() {
        assert_eq!(bin_index(1.0), 1023 * 32);
        assert_eq!(bin_index(1.5), 1023 * 32 + 16);
        assert_eq!(bin_index(f64::MAX), 2046 * 32 + 31);
        assert_eq!(bin_index(f64::from_bits(1)), 0);
    }

    #[test]
    fn bounds_contain_their_values_and_are_narrow() {
        for v in [1e-300, 1e-3, 0.7, 1.0, 1.03, 3.0, 1234.5, 1e300] {
            let (lo, hi) = bin_bounds(bin_index(v));
            assert!(lo <= v && v < hi, "{v}: [{lo}, {hi})");
            assert!(hi / lo <= 1.0 + 1.0 / 32.0 + 1e-15);
        }
        assert_eq!(bin_bounds(2046 * 32 + 31).1, f64::INFINITY);
    }

    fn val(e: u64, m: u64) -> f64 {
        f64::from_bits((e << 52) | (m << 47))
    }

    /// Same sequence as the plausibility-core sketch test it was ported from.
    #[test]
    fn collapses_low_bins_at_65() {
        let mut s = QuantileSketch::<64>::new();
        for k in 0..64u64 {
            s.insert(val(1000 + k, 0));
        }
        assert_eq!(s.len(), 64);
        assert!(!s.is_collapsed());
        s.insert(val(2000, 0));
        assert!(s.is_collapsed());
        let b: [(u16, u64); 64] = core::array::from_fn(|i| s.bins().nth(i).unwrap());
        assert_eq!(b[0], (1000 * 32, 2));
        assert_eq!(b[1], (1002 * 32, 1));
        assert_eq!(b[63], (2000 * 32, 1));
        s.insert(val(10, 0));
        assert_eq!(s.bins().next(), Some((10 * 32, 3)));
        assert_eq!(s.bins().nth(1), Some((1002 * 32, 1)));
        s.insert(val(500, 0));
        assert_eq!(s.bins().next(), Some((10 * 32, 4)));
        s.insert(val(1500, 3));
        assert_eq!(s.bins().next(), Some((10 * 32, 5)));
        assert!(s.bins().any(|b| b == (1500 * 32 + 3, 1)));
        assert_eq!(s.count(), 68);
        assert!(s.is_valid());
    }
}
