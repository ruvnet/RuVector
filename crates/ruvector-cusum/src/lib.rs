//! # ruvector-cusum
//!
//! Two-sided tabular CUSUM (cumulative sum) drift detection for streams of
//! scalar observations, with an optional self-starting baseline.
//!
//! The detector keeps two one-sided sums (Page, 1954; the tabular form in
//! Montgomery, *Introduction to Statistical Quality Control*, ch. 9):
//!
//! ```text
//!   z_t  = (x_t - mu0) / sigma                    standardised observation
//!   S+_t = max(0, S+_{t-1} + z_t - k)             evidence of an upward shift
//!   S-_t = max(0, S-_{t-1} - z_t - k)             evidence of a downward shift
//!   alarm when S+_t > h or S-_t > h
//! ```
//!
//! `k` (the allowance) and `h` (the decision interval) are in units of the
//! baseline standard deviation. `k = 0.5`, `h = 5` is the textbook choice for
//! detecting a sustained one-sigma shift. Unlike a fixed `mean + n*sigma`
//! threshold, the sums accumulate small persistent deviations, so slow drift
//! is detected while isolated outliers decay away.
//!
//! The baseline (`mu0`, `sigma`) is either given ([`Cusum::with_target`]) or
//! estimated from the first `warmup` observations ([`Cusum::new`]) with
//! Welford's algorithm. A floor on `sigma` keeps near-constant series (for
//! example a perfectly regular sampling interval) from alarming on the first
//! tiny deviation.
//!
//! The crate has no dependencies and is `no_std`.
//!
//! ```
//! use ruvector_cusum::{Cusum, CusumConfig, Direction};
//!
//! let mut c = Cusum::with_target(CusumConfig::default(), 10.0, 1.0);
//! // In control: no alarm.
//! for _ in 0..100 {
//!     assert!(c.update(10.0).is_none());
//! }
//! // A sustained +1.5 sigma shift alarms within a few samples.
//! let alarm = (0..20).find_map(|_| c.update(11.5)).expect("shift detected");
//! assert_eq!(alarm.direction, Direction::Up);
//! ```
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// Detector parameters. `k` and `h` are in units of the baseline sigma.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CusumConfig {
    /// Allowance (slack) subtracted from each standardised deviation. Usually
    /// half the shift to be detected, in sigmas.
    pub k: f64,
    /// Decision interval: alarm when either one-sided sum exceeds `h`.
    pub h: f64,
    /// Number of observations used to estimate the baseline when no target is
    /// given. Must be at least 2 for a sigma estimate.
    pub warmup: u32,
    /// Absolute lower bound on sigma (in the units of the observations).
    pub min_sigma: f64,
    /// Lower bound on sigma relative to `|mu0|`, e.g. `0.01` = 1% of the mean.
    pub min_relative_sigma: f64,
    /// Reset both sums to zero after an alarm, so the next alarm needs fresh
    /// evidence. If false the sums keep growing while the shift persists.
    pub reset_on_alarm: bool,
}

impl Default for CusumConfig {
    fn default() -> Self {
        CusumConfig {
            k: 0.5,
            h: 5.0,
            warmup: 30,
            min_sigma: 1e-9,
            min_relative_sigma: 0.0,
            reset_on_alarm: true,
        }
    }
}

/// Direction of a detected shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// The mean moved above the baseline.
    Up,
    /// The mean moved below the baseline.
    Down,
}

/// An alarm raised by [`Cusum::update`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Alarm {
    /// Direction of the shift.
    pub direction: Direction,
    /// The one-sided sum that crossed `h` (in sigmas), before any reset.
    pub statistic: f64,
    /// Zero-based index of the observation that raised the alarm, counting
    /// only finite observations after warm-up.
    pub index: u64,
    /// Estimated index at which the shift began: the last observation at
    /// which the alarming sum was zero, plus one.
    pub onset: u64,
}

/// Running mean and variance (Welford).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Welford {
    n: u32,
    mean: f64,
    m2: f64,
}

impl Welford {
    fn push(&mut self, x: f64) {
        self.n += 1;
        let d = x - self.mean;
        self.mean += d / self.n as f64;
        self.m2 += d * (x - self.mean);
    }
    fn sigma(&self) -> f64 {
        if self.n < 2 {
            0.0
        } else {
            libm_sqrt(self.m2 / (self.n - 1) as f64)
        }
    }
}

/// `f64::sqrt` is not in `core`; Newton iteration is exact enough for a
/// standard deviation and keeps the crate `no_std` without `libm`.
fn libm_sqrt(v: f64) -> f64 {
    if v <= 0.0 || !v.is_finite() {
        return if v.is_nan() { f64::NAN } else { v.max(0.0) };
    }
    // Initial guess from the exponent, then Newton steps.
    let mut x = f64::from_bits((v.to_bits() >> 1) + (1023u64 << 51));
    for _ in 0..8 {
        x = 0.5 * (x + v / x);
    }
    x
}

/// Two-sided tabular CUSUM detector.
#[derive(Debug, Clone, PartialEq)]
pub struct Cusum {
    cfg: CusumConfig,
    warm: Welford,
    target: Option<(f64, f64)>,
    pos: f64,
    neg: f64,
    pos_zero_at: u64,
    neg_zero_at: u64,
    n: u64,
    alarms: u64,
    self_starting: bool,
}

impl Cusum {
    /// A self-starting detector: the first `cfg.warmup` finite observations
    /// estimate the baseline mean and sigma.
    pub fn new(cfg: CusumConfig) -> Self {
        Cusum {
            cfg,
            warm: Welford::default(),
            target: None,
            pos: 0.0,
            neg: 0.0,
            pos_zero_at: 0,
            neg_zero_at: 0,
            n: 0,
            alarms: 0,
            self_starting: true,
        }
    }

    /// A detector with a known baseline mean and sigma (no warm-up).
    pub fn with_target(cfg: CusumConfig, mean: f64, sigma: f64) -> Self {
        let mut c = Cusum::new(cfg);
        c.self_starting = false;
        c.target = Some((mean, c.floor_sigma(mean, sigma)));
        c
    }

    fn floor_sigma(&self, mean: f64, sigma: f64) -> f64 {
        let rel = self.cfg.min_relative_sigma * if mean < 0.0 { -mean } else { mean };
        let s = if sigma.is_finite() { sigma } else { 0.0 };
        s.max(self.cfg.min_sigma).max(rel)
    }

    /// Feed one observation. Non-finite values are ignored. Returns an alarm
    /// if either sum crosses `h`; if both cross on the same step the larger
    /// wins.
    pub fn update(&mut self, x: f64) -> Option<Alarm> {
        if !x.is_finite() {
            return None;
        }
        let (mu, sigma) = match self.target {
            Some(t) => t,
            None => {
                self.warm.push(x);
                if self.warm.n >= self.cfg.warmup.max(2) {
                    let t = (
                        self.warm.mean,
                        self.floor_sigma(self.warm.mean, self.warm.sigma()),
                    );
                    self.target = Some(t);
                }
                return None;
            }
        };
        let i = self.n;
        self.n += 1;
        let z = (x - mu) / sigma;
        self.pos = (self.pos + z - self.cfg.k).max(0.0);
        self.neg = (self.neg - z - self.cfg.k).max(0.0);
        if self.pos == 0.0 {
            self.pos_zero_at = self.n;
        }
        if self.neg == 0.0 {
            self.neg_zero_at = self.n;
        }
        let up = self.pos > self.cfg.h;
        let down = self.neg > self.cfg.h;
        if !up && !down {
            return None;
        }
        let alarm = if up && (!down || self.pos >= self.neg) {
            Alarm {
                direction: Direction::Up,
                statistic: self.pos,
                index: i,
                onset: self.pos_zero_at,
            }
        } else {
            Alarm {
                direction: Direction::Down,
                statistic: self.neg,
                index: i,
                onset: self.neg_zero_at,
            }
        };
        self.alarms += 1;
        if self.cfg.reset_on_alarm {
            self.reset_sums();
        }
        Some(alarm)
    }

    /// Clear both sums, keeping the baseline.
    pub fn reset_sums(&mut self) {
        self.pos = 0.0;
        self.neg = 0.0;
        self.pos_zero_at = self.n;
        self.neg_zero_at = self.n;
    }

    /// Clear the sums and forget the baseline. A self-starting detector warms
    /// up again; one built with [`Cusum::with_target`] keeps its target.
    pub fn rebaseline(&mut self) {
        self.reset_sums();
        if self.self_starting {
            self.warm = Welford::default();
            self.target = None;
        }
    }

    /// Replace the baseline with a new mean and sigma and clear the sums.
    pub fn set_target(&mut self, mean: f64, sigma: f64) {
        self.target = Some((mean, self.floor_sigma(mean, sigma)));
        self.reset_sums();
    }

    /// Upper one-sided sum, in sigmas.
    pub fn upper(&self) -> f64 {
        self.pos
    }

    /// Lower one-sided sum, in sigmas.
    pub fn lower(&self) -> f64 {
        self.neg
    }

    /// `max(upper, lower)`: a single drift score in sigmas, suitable for
    /// gates that compare a CUSUM score with a threshold.
    pub fn score(&self) -> f64 {
        self.pos.max(self.neg)
    }

    /// Baseline `(mean, sigma)` once known.
    pub fn target(&self) -> Option<(f64, f64)> {
        self.target
    }

    /// True while the self-starting baseline is still being estimated.
    pub fn is_warming_up(&self) -> bool {
        self.target.is_none()
    }

    /// Finite observations processed after warm-up.
    pub fn observations(&self) -> u64 {
        self.n
    }

    /// Alarms raised so far.
    pub fn alarms(&self) -> u64 {
        self.alarms
    }

    /// The configuration in use.
    pub fn config(&self) -> &CusumConfig {
        &self.cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqrt_is_accurate() {
        for v in [1e-12, 0.25, 1.0, 2.0, 1234.5, 1e12] {
            let r = libm_sqrt(v);
            assert!((r * r - v).abs() <= v * 1e-12, "{v}: {r}");
        }
        assert_eq!(libm_sqrt(0.0), 0.0);
    }

    #[test]
    fn welford_matches_two_pass() {
        let xs = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let mut w = Welford::default();
        xs.iter().for_each(|&x| w.push(x));
        assert!((w.mean - 5.0).abs() < 1e-12);
        // Sample variance = 32 / 7.
        assert!((w.sigma() - libm_sqrt(32.0 / 7.0)).abs() < 1e-12);
    }
}
