//! Property tests: merge is exactly commutative and associative, equals
//! inserting every value into one sketch, is insertion-order independent,
//! and quantiles stay within their stated error.

use proptest::prelude::*;
use ruvector_quantile_sketch::{QuantileSketch, MAX_RELATIVE_ERROR};

fn value() -> impl Strategy<Value = f64> {
    prop_oneof![
        8 => 1e-6f64..1e9,
        // Narrow range: many duplicates per bucket.
        4 => 100.0f64..140.0,
        // Exact powers of two: bucket boundaries.
        2 => (0i32..40).prop_map(|e| 2f64.powi(e - 20)),
        1 => Just(0.0),
        1 => -1e6f64..-1e-6,
        1 => prop_oneof![Just(f64::NAN), Just(f64::INFINITY), Just(f64::NEG_INFINITY)],
    ]
}

fn values() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(value(), 0..300)
}

fn build<const N: usize>(vs: &[f64]) -> QuantileSketch<N> {
    let mut s = QuantileSketch::new();
    vs.iter().for_each(|&v| s.insert(v));
    s
}

/// Exact order statistic with the same rank rule as `quantile`.
fn exact(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q) as usize]
}

fn check_merge_laws<const N: usize>(a: &[f64], b: &[f64], c: &[f64]) -> Result<(), TestCaseError> {
    let (sa, sb, sc) = (build::<N>(a), build::<N>(b), build::<N>(c));
    // Commutative.
    prop_assert_eq!(
        QuantileSketch::merged(&sa, &sb),
        QuantileSketch::merged(&sb, &sa)
    );
    // Associative.
    let left = QuantileSketch::merged(&QuantileSketch::merged(&sa, &sb), &sc);
    let right = QuantileSketch::merged(&sa, &QuantileSketch::merged(&sb, &sc));
    prop_assert_eq!(left, right);
    // Equal to one sketch over the concatenation, in either order.
    let all: Vec<f64> = a.iter().chain(b).chain(c).copied().collect();
    prop_assert_eq!(left, build::<N>(&all));
    let rev: Vec<f64> = all.iter().rev().copied().collect();
    prop_assert_eq!(left, build::<N>(&rev));
    prop_assert!(left.is_valid());
    prop_assert_eq!(left.total(), all.len() as u64);
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

    #[test]
    fn merge_laws_n4(a in values(), b in values(), c in values()) {
        check_merge_laws::<4>(&a, &b, &c)?;
    }

    #[test]
    fn merge_laws_n16(a in values(), b in values(), c in values()) {
        check_merge_laws::<16>(&a, &b, &c)?;
    }

    #[test]
    fn merge_laws_n64(a in values(), b in values(), c in values()) {
        check_merge_laws::<64>(&a, &b, &c)?;
    }

    #[test]
    fn quantiles_within_error(vs in values(), q in 0.0f64..=1.0) {
        for s in [build::<64>(&vs)] {
            let mut sorted: Vec<f64> = vs.iter().copied().filter(|v| v.is_finite() && *v >= 0.0).collect();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if sorted.is_empty() {
                prop_assert_eq!(s.quantile(q), None);
                continue;
            }
            let x = exact(&sorted, q);
            let est = s.quantile(q).unwrap();
            let (lo, hi) = s.quantile_bounds(q).unwrap();
            prop_assert!(lo <= x && x <= hi, "exact {} outside [{}, {}]", x, lo, hi);
            prop_assert!(lo <= est && est <= hi);
            if !s.is_collapsed() {
                let err = if x == 0.0 { est } else { (est - x).abs() / x };
                prop_assert!(err <= MAX_RELATIVE_ERROR + 1e-12, "q {} exact {} est {} err {}", q, x, est, err);
            }
        }
    }

    #[test]
    fn collapsed_sketch_bounds_still_hold(vs in prop::collection::vec(1e-6f64..1e9, 1..400), q in 0.0f64..=1.0) {
        let s = build::<4>(&vs);
        let mut sorted = vs.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let x = exact(&sorted, q);
        let (lo, hi) = s.quantile_bounds(q).unwrap();
        prop_assert!(lo <= x && x <= hi, "exact {} outside [{}, {}]", x, lo, hi);
    }

    #[test]
    fn from_parts_round_trips(vs in values()) {
        let s = build::<16>(&vs);
        let bins: Vec<(u16, u64)> = s.bins().collect();
        let mm = s.min_positive().zip(s.max());
        let t = QuantileSketch::<16>::from_parts(
            s.zero_count(), s.negative_count(), s.nonfinite_count(), s.is_collapsed(), mm, &bins,
        );
        prop_assert_eq!(t, Some(s));
    }
}
