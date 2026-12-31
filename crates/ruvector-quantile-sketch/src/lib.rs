//! # ruvector-quantile-sketch
//!
//! A fixed-size, mergeable, log-bucket quantile sketch ([`QuantileSketch`])
//! and time-windowed summaries built from it ([`WindowedSketch`]). `no_std`,
//! no dependencies, no allocation, `forbid(unsafe_code)`.
//!
//! ## Buckets
//!
//! A finite positive `f64` is binned by its bit pattern: the 11 exponent bits
//! and the top 5 mantissa bits give the bucket index `e * 32 + m`
//! ([`bin_index`]). Every bucket `[lo, hi)` has `hi / lo <= 1 + 1/32`, so the
//! bucket midpoint is within `1/64` (about 1.6%) of any value in the bucket,
//! for normal (non-subnormal) values. Zero, negative and non-finite values are
//! counted separately and are not binned; quantiles are over zero and the
//! positive values.
//!
//! ## Fixed size and collapsing
//!
//! A sketch holds at most `N` buckets (64 by default). When a value would
//! need bucket `N + 1`, the two lowest buckets merge at the lower index
//! (a "collapsing lowest" policy, as in DDSketch). The result is a
//! deterministic function of the multiset of inserted values: if it has at
//! most `N` distinct bucket indices every bucket is exact; otherwise the
//! highest `N - 1` buckets are exact and the lowest bucket holds the count of
//! everything below them at the smallest index seen. Accuracy is therefore
//! kept for the upper quantiles (latency, lag, intervals) and given up only
//! for the lowest values when the data span more than `N - 1` buckets
//! (`(N - 1) / 32` octaves, about a factor of 4 x 10^5 for `N = 64`).
//! [`QuantileSketch::quantile_bounds`] reports a guaranteed interval either way.
//!
//! ## Merging
//!
//! Because the state is a function of the multiset, [`QuantileSketch::merge`]
//! is exactly commutative and associative, and merging sketches equals
//! inserting all their values into one sketch. Sketches built on different
//! threads, hosts or time windows can be combined in any order with the same
//! result. The property tests check this bit for bit.
//!
//! ```
//! use ruvector_quantile_sketch::QuantileSketch;
//!
//! let mut a = QuantileSketch::<64>::new();
//! let mut b = QuantileSketch::<64>::new();
//! for i in 1..=500 { a.insert(i as f64); }
//! for i in 501..=1000 { b.insert(i as f64); }
//! a.merge(&b);
//! let p99 = a.quantile(0.99).unwrap();
//! assert!((p99 - 990.0).abs() / 990.0 < 1.0 / 64.0);
//! ```
//!
//! Origin: ported from the hot-path summary sketch of the plausibility
//! telemetry filter (<https://github.com/adrianco/plausibility>, MIT), with
//! merge, quantiles, bounds and windowing added.
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod sketch;
mod window;

pub use sketch::{bin_bounds, bin_index, QuantileSketch, DEFAULT_BINS, MAX_RELATIVE_ERROR};
pub use window::WindowedSketch;
