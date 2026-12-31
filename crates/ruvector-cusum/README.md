# ruvector-cusum

Two-sided tabular CUSUM drift detection with a self-starting baseline. No
dependencies, `no_std`, `forbid(unsafe_code)`.

```rust
use ruvector_cusum::{Cusum, CusumConfig, Direction};

// Estimate the baseline from the first 60 samples; alarm on a sustained
// shift of about two sigma (k = 1, h = 10).
let cfg = CusumConfig { k: 1.0, h: 10.0, warmup: 60, ..CusumConfig::default() };
let mut detector = Cusum::new(cfg);
for x in [10.0, 10.2, 9.9 /* ... */] {
    if let Some(alarm) = detector.update(x) {
        println!("{:?} shift, began near sample {}", alarm.direction, alarm.onset);
    }
}
// A single score for threshold gates (for example neural-trader-coherence's
// GateContext::cusum_score):
let score = detector.score();
```

## What it does

For each finite observation `x` the detector standardises against the
baseline, `z = (x - mu0) / sigma`, and updates

```text
S+ = max(0, S+ + z - k)     upward shift evidence
S- = max(0, S- - z - k)     downward shift evidence
```

and raises an `Alarm` when either sum exceeds `h`. `k` and `h` are in
sigmas. The alarm carries the direction, the statistic, the sample index and
an onset estimate (the last time the alarming sum was zero).

* **Self-starting baseline**: `Cusum::new` estimates `mu0` and `sigma` from
  the first `warmup` observations (Welford). `Cusum::with_target` takes them
  as given; `set_target` and `rebaseline` replace them.
* **Sigma floors**: `min_sigma` (absolute) and `min_relative_sigma`
  (fraction of `|mu0|`) stop near-constant series, such as a regular
  sampling interval, from alarming on the first tiny deviation.
* **Reset policy**: by default both sums reset after an alarm, so a
  persistent shift alarms again only after fresh evidence.
* Non-finite observations are ignored.

## Evidence

`examples/simulator_drift.rs` runs one detector per series over a run of the
[plausibility telemetry simulator](https://github.com/adrianco/plausibility)
and scores the alarms against the run's ground truth. In the `slow-leak`
scenario, one zone's telemetry path degrades over hours (lag drifts up by
1.6 s, 12% of samples are dropped); `clean-run` has no injections.

```bash
# in a checkout of github.com/adrianco/plausibility
for seed in 1 2 3 4 5; do
  for sc in slow-leak clean-run; do
    cargo run --release -p plausibility-sim -- run \
      --scenario scenarios/$sc.toml --seed $seed --out /tmp/sim/$sc-$seed
  done
done
# in this repository
cargo run --release -p ruvector-cusum --example simulator_drift -- \
  --signal lag --k 1 --h 10 /tmp/sim/slow-leak-{1,2,3,4,5} /tmp/sim/clean-run-{1,2,3,4,5}
```

Results over seeds 1 to 5 (94 series per run; slow-leak runs are 3 simulated
hours, clean runs 1 hour):

| Signal | k | h | Window | Injected series detected | Median delay | False alarms, slow-leak (5 runs) | False alarms, clean-run (5 runs) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lag | 1 | 10 | per sample | 160 / 160 | 129 to 145 s | 3 | 1 |
| lag | 0.5 | 5 | per sample | 160 / 160 | 74 to 90 s | 5575 | 2344 |
| interval | 1 | 10 | per sample | 140 / 155 | 412 to 820 s | 0 | 0 |
| interval | 0.5 | 5 | 60 s mean | 155 / 155 | 900 to 1080 s | 107 | 22 |

The textbook `k = 0.5, h = 5` has an in-control average run length of a few
hundred samples, which at one sample per second per series is several false
alarms per series-hour; for per-sample telemetry use a larger `h` or average
over windows first.

## Relation to other ruVector code

`neural-trader-coherence` gates on a precomputed `cusum_score`
(`ThresholdGate::evaluate` compares it with `GateConfig::cusum_threshold`);
`neural-trader-strategies/src/coherence_bridge.rs` currently fills it with a
sum of absolute price moves. `ruvector-consciousness/src/streaming.rs` has an
inline two-sided CUSUM without an allowance term. This crate is a reusable
detector any of them can call; `Cusum::score()` returns a value in sigmas
suitable for those gates.

## References

* E. S. Page, "Continuous Inspection Schemes", *Biometrika* 41 (1954).
* D. C. Montgomery, *Introduction to Statistical Quality Control*, chapter 9
  (tabular CUSUM).

## License

MIT OR Apache-2.0
