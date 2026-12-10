use ruvector_cusum::{Cusum, CusumConfig, Direction};

/// Deterministic approximately standard-normal noise (Irwin-Hall, 12 uniforms).
struct Noise(u64);
impl Noise {
    fn uniform(&mut self) -> f64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

#[test]
fn constant_stream_never_alarms() {
    let mut c = Cusum::new(CusumConfig::default());
    for _ in 0..10_000 {
        assert!(c.update(42.0).is_none());
    }
    assert_eq!(c.score(), 0.0);
}

#[test]
fn self_starting_baseline_is_estimated_from_warmup() {
    let cfg = CusumConfig {
        warmup: 4,
        ..CusumConfig::default()
    };
    let mut c = Cusum::new(cfg);
    for x in [1.0, 2.0, 3.0] {
        c.update(x);
        assert!(c.is_warming_up());
    }
    c.update(4.0);
    let (mu, sigma) = c.target().unwrap();
    assert!((mu - 2.5).abs() < 1e-12);
    assert!((sigma - (5.0f64 / 3.0).sqrt()).abs() < 1e-12);
    assert_eq!(c.observations(), 0);
}

#[test]
fn detects_upward_and_downward_shifts() {
    for (shift, dir) in [(1.0, Direction::Up), (-1.0, Direction::Down)] {
        let mut c = Cusum::with_target(CusumConfig::default(), 0.0, 1.0);
        let mut noise = Noise(7);
        for _ in 0..200 {
            c.update(noise.normal());
        }
        let alarms_before = c.alarms();
        let a = (0..200)
            .find_map(|_| c.update(shift + noise.normal()))
            .expect("one-sigma shift detected within 200 samples");
        assert_eq!(a.direction, dir);
        assert!(a.statistic > 5.0);
        assert!(a.onset <= a.index);
        // The onset estimate lies near the true change at index 200.
        assert!(
            a.onset >= 150,
            "onset {} index {} prior alarms {alarms_before}",
            a.onset,
            a.index
        );
    }
}

#[test]
fn ramp_is_detected_and_onset_is_near_the_start_of_the_ramp() {
    let mut c = Cusum::with_target(CusumConfig::default(), 100.0, 5.0);
    let mut noise = Noise(11);
    for _ in 0..500 {
        c.update(100.0 + 5.0 * noise.normal());
    }
    // Slow drift: +0.05 sigma per sample.
    let a = (0..1000)
        .find_map(|t| c.update(100.0 + 0.25 * t as f64 + 5.0 * noise.normal()))
        .expect("ramp detected");
    assert_eq!(a.direction, Direction::Up);
    assert!(a.index >= 500 && a.index < 600, "index {}", a.index);
}

#[test]
fn in_control_false_alarm_rate_is_low() {
    // Average run length in control for k = 0.5, h = 5 is several hundred
    // samples for normal noise; check the empirical rate is well under 1/200.
    let mut c = Cusum::with_target(CusumConfig::default(), 0.0, 1.0);
    let mut noise = Noise(3);
    let n = 200_000;
    for _ in 0..n {
        c.update(noise.normal());
    }
    let rate = c.alarms() as f64 / n as f64;
    assert!(rate < 1.0 / 200.0, "false alarm rate {rate}");
    assert!(
        c.alarms() > 0,
        "a finite ARL means some alarms over 200k samples"
    );
}

#[test]
fn isolated_outlier_decays_without_alarm() {
    let mut c = Cusum::with_target(CusumConfig::default(), 0.0, 1.0);
    assert!(c.update(4.0).is_none());
    assert!((c.upper() - 3.5).abs() < 1e-12);
    for _ in 0..7 {
        assert!(c.update(0.0).is_none());
    }
    assert_eq!(c.upper(), 0.0);
}

#[test]
fn non_finite_values_are_ignored() {
    let mut c = Cusum::with_target(CusumConfig::default(), 0.0, 1.0);
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(c.update(x).is_none());
    }
    assert_eq!(c.observations(), 0);
}

#[test]
fn reset_policy() {
    let keep = CusumConfig {
        reset_on_alarm: false,
        ..CusumConfig::default()
    };
    let mut c = Cusum::with_target(keep, 0.0, 1.0);
    let alarms = (0..20).filter(|_| c.update(3.0).is_some()).count();
    // Without reset every step after the first crossing alarms.
    assert_eq!(alarms, 18);
    let mut c = Cusum::with_target(CusumConfig::default(), 0.0, 1.0);
    let alarms = (0..20).filter(|_| c.update(3.0).is_some()).count();
    // With reset an alarm needs three fresh steps of 2.5 each.
    assert_eq!(alarms, 6);
}

#[test]
fn sigma_floors_stop_alarms_on_near_constant_series() {
    // A perfectly regular 1000 ms interval with one 1 ms jitter.
    let cfg = CusumConfig {
        warmup: 10,
        min_relative_sigma: 0.01,
        ..CusumConfig::default()
    };
    let mut c = Cusum::new(cfg);
    for _ in 0..10 {
        c.update(1000.0);
    }
    assert_eq!(c.target().unwrap().1, 10.0);
    for _ in 0..1000 {
        assert!(c.update(1001.0).is_none());
    }
    // Without the floor the same jitter alarms.
    let mut c = Cusum::new(CusumConfig {
        warmup: 10,
        ..CusumConfig::default()
    });
    for _ in 0..10 {
        c.update(1000.0);
    }
    assert!((0..10).any(|_| c.update(1001.0).is_some()));
}

#[test]
fn rebaseline_restarts_warmup_only_when_self_starting() {
    let cfg = CusumConfig {
        warmup: 2,
        ..CusumConfig::default()
    };
    let mut c = Cusum::new(cfg);
    c.update(1.0);
    c.update(3.0);
    assert!(!c.is_warming_up());
    c.rebaseline();
    assert!(c.is_warming_up());
    let mut t = Cusum::with_target(cfg, 0.0, 1.0);
    t.rebaseline();
    assert_eq!(t.target(), Some((0.0, 1.0)));
}
