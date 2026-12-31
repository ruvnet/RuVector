use ruvector_quantile_sketch::{QuantileSketch, WindowedSketch};

#[test]
fn windows_rotate_and_expire() {
    let mut w = WindowedSketch::<3>::new(10);
    assert!(w.window(0).is_none());
    for t in 0..10 {
        w.insert(t, 1.0);
    }
    w.insert(15, 2.0);
    w.insert(25, 3.0);
    assert_eq!(w.head_epoch(), Some(2));
    assert_eq!(w.window(0).unwrap().count(), 1);
    assert_eq!(w.window(2).unwrap().count(), 10);
    assert_eq!(w.summary(3).count(), 12);
    // Epoch 3 evicts epoch 0.
    w.insert(31, 4.0);
    assert_eq!(w.summary(3).count(), 3);
    assert!(w.window(3).is_none());
    // A value for epoch 0 is now late.
    assert!(!w.insert(5, 9.0));
    assert_eq!(w.late(), 1);
    // A jump far ahead clears everything.
    w.insert(1000, 5.0);
    assert_eq!(w.summary(3).count(), 1);
}

#[test]
fn summary_equals_one_sketch_over_the_same_values() {
    let mut w = WindowedSketch::<5>::new(1_000);
    let mut s = QuantileSketch::<64>::new();
    for t in 0..5_000u64 {
        let v = 1.0 + (t * 7919 % 1000) as f64;
        w.insert(t, v);
        s.insert(v);
    }
    assert_eq!(w.summary(5), s);
    assert_eq!(w.summary(1).count(), 1000);
}

#[test]
fn merge_aligns_windows_by_epoch() {
    let mut a = WindowedSketch::<4>::new(10);
    let mut b = WindowedSketch::<4>::new(10);
    let mut both = WindowedSketch::<4>::new(10);
    for t in 0..40u64 {
        a.insert(t, t as f64 + 1.0);
        both.insert(t, t as f64 + 1.0);
    }
    for t in 20..60u64 {
        b.insert(t, 2.0 * t as f64);
        both.insert(t, 2.0 * t as f64);
    }
    a.merge(&b);
    assert_eq!(a.head_epoch(), Some(5));
    for age in 0..4 {
        assert_eq!(a.window(age), both.window(age), "age {age}");
    }
}

#[test]
#[should_panic(expected = "window widths differ")]
fn merge_rejects_different_widths() {
    let mut a = WindowedSketch::<2>::new(10);
    a.merge(&WindowedSketch::<2>::new(20));
}
