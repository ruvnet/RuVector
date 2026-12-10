# ruvector-quantile-sketch

A fixed-size, mergeable quantile sketch and time-windowed summaries built
from it. `no_std`, no dependencies, no allocation, `forbid(unsafe_code)`.

```rust
use ruvector_quantile_sketch::{QuantileSketch, WindowedSketch};

// One sketch per shard, merged in any order.
let mut a = QuantileSketch::<64>::new();
let mut b = QuantileSketch::<64>::new();
a.insert(12.5);
b.insert(340.0);
a.merge(&b);
let p99 = a.quantile(0.99);
let (lo, hi) = a.quantile_bounds(0.99).unwrap(); // guaranteed to contain the exact value

// Sixty one-second windows (timestamps in ns); p99 over the last 10 s.
let mut w = WindowedSketch::<60, 64>::new(1_000_000_000);
w.insert(1_700_000_000_000_000_000, 42.0);
let last_10s = w.summary(10).quantile(0.99);
```

## Design

* **Buckets from the bit pattern.** A positive value's bucket index is its
  exponent and top 5 mantissa bits (`bits >> 47`). Each bucket spans a ratio
  of at most `1 + 1/32`, so the bucket midpoint is within `1/64` (1.56%) of
  every value in it (`MAX_RELATIVE_ERROR`). Binning is one shift; no
  logarithm.
* **Fixed size.** At most `N` buckets (default 64; about 1 KiB). When a value
  needs bucket `N + 1`, the two lowest merge at the lower index. Accuracy is
  kept for upper quantiles, which matter for latency, lag and intervals.
* **Exact merge laws.** The sketch state is a deterministic function of the
  multiset of values inserted (`N` or fewer distinct buckets: all exact; more:
  the top `N - 1` exact and the rest summed at the smallest index). `merge`
  is therefore commutative and associative bit for bit, and merging equals
  inserting everything into one sketch. Proptests check this for `N` = 4, 16
  and 64.
* **Honest bounds.** `quantile_bounds(q)` returns an interval guaranteed to
  contain the exact order statistic, including when it falls in a collapsed
  bucket; `is_collapsed()` says whether any collapsing has happened.
* **Other values.** Zeros are counted and take part in quantiles. Negative,
  NaN and infinite values are counted (`negative_count`, `nonfinite_count`)
  but not binned. Subnormal values (below 2.2e-308) are binned linearly and
  lose the relative-error bound.
* **Windows.** `WindowedSketch<W, N>` is a ring of `W` epoch-aligned
  windows; `summary(k)` merges the newest `k`. Late values are counted and
  dropped. Rings with the same width merge window by window.

Quantiles use the rank `floor(q * (count - 1))` (0-based ascending) over zero
and the positive values; the estimate is the bucket midpoint clamped to the
observed minimum and maximum.

## Evidence

### Accuracy on simulator telemetry

`examples/simulator_accuracy.rs` sketches every series of runs of the
[plausibility telemetry simulator](https://github.com/adrianco/plausibility)
and compares quantiles with exact order statistics:

```bash
# in a checkout of github.com/adrianco/plausibility
for seed in 1 2 3 4 5; do
  for sc in slow-leak clean-run; do
    cargo run --release -p plausibility-sim -- run \
      --scenario scenarios/$sc.toml --seed $seed --out /tmp/sim/$sc-$seed
  done
done
# in this repository
cargo run --release -p ruvector-quantile-sketch --example simulator_accuracy -- \
  /tmp/sim/slow-leak-{1,2,3,4,5} /tmp/sim/clean-run-{1,2,3,4,5}
```

Seeds 1 to 5 of `slow-leak` and `clean-run`: 940 series-runs, about 2.8
million values per signal. Relative error is median / max over series,
excluding quantiles that fell in a collapsed bucket (counted separately;
their exact value was inside `quantile_bounds` in every case).

| Signal | Sketches collapsed | Quantiles in a collapsed bucket | Exact inside bounds | 4-shard merge equals whole | p50 | p90 | p99 | p99.9 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| value | 0 / 940 | 0 | all | all | 0.21% / 1.56% | 0.16% / 1.56% | 0.03% / 1.56% | 0.00% / 1.47% | 0.00% / 1.48% |
| lag (ms) | 160 / 940 | 5 | all | all | 0.56% / 1.44% | 0.56% / 1.49% | 0.54% / 1.40% | 0.31% / 1.47% | 0.00% / 1.43% |
| interval (ms) | 0 / 940 | 0 | all | all | 0.00% / 1.12% | 0.00% / 1.12% | 0.00% / 1.17% | 0.00% / 1.12% | 0.00% / 0.80% |

The 160 collapsed lag sketches are the injected series of `slow-leak`, whose
lag drifts across more than two octaves (more than 64 buckets).

### Speed

`cargo bench -p ruvector-quantile-sketch` (criterion; Apple M5 Pro, rustc
1.100, shared machine so treat as indicative), 100k log-uniform values
spanning six decades:

| Benchmark | Time |
| --- | --- |
| Insert 100k into `QuantileSketch<64>` | 641 us (156 M values/s) |
| Insert 100k into `WindowedSketch<60, 64>` | 1.51 ms (66 M values/s) |
| Exact baseline: sort the same 100k values | 1.27 ms |
| Merge two full `QuantileSketch<64>` | 313 ns |
| `quantile(0.99)` on a full sketch | 61 ns |
| `summary(60)` over a 60-window ring | 18.4 us |

## Origin

Ported from the hot-path summary sketch of the plausibility telemetry filter
(`crates/plausibility-core/src/sketch.rs` in
[adrianco/plausibility](https://github.com/adrianco/plausibility), MIT, same
author), with merge, quantiles, bounds and windowing added. Counts widen from
`u32` to `u64` and the bucket count is a const generic.

## License

MIT
