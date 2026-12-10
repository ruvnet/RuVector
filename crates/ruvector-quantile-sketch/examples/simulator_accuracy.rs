//! Quantile accuracy against exact order statistics on telemetry from the
//! plausibility simulator (<https://github.com/adrianco/plausibility>).
//!
//! For every series in each run's `input.jsonl`, three signals are sketched:
//! the sample `value`, the delivery lag (`arrival_ns - event_ns`, ms) and the
//! sampling interval (difference of consecutive `event_ns`, ms). For each
//! signal and quantile the example reports the median and maximum relative
//! error of `QuantileSketch<64>` against the exact order statistic (same rank
//! rule), whether every exact value lay inside `quantile_bounds`, and whether
//! sketches built on four shards (round-robin) and merged equal the sketch
//! built over the whole series.
//!
//! ```text
//! cargo run --release -p ruvector-quantile-sketch --example simulator_accuracy -- RUN_DIR [RUN_DIR ...]
//! ```

use ruvector_quantile_sketch::QuantileSketch;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};

const QS: [f64; 5] = [0.5, 0.9, 0.99, 0.999, 1.0];
const SIGNALS: [&str; 3] = ["value", "lag_ms", "interval_ms"];

#[derive(Default)]
struct Series {
    raw: [Vec<f64>; 3],
    prev_event: Option<u64>,
}

fn as_u64(v: &Value) -> u64 {
    v.as_u64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        .unwrap_or(0)
}

#[derive(Default)]
struct Agg {
    series: usize,
    collapsed: usize,
    values: u64,
    errors: Vec<Vec<f64>>,
    in_collapsed: usize,
    bounds_ok: bool,
    merge_ok: bool,
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

fn main() {
    let runs: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        !runs.is_empty(),
        "give at least one simulator run directory"
    );
    let mut aggs: Vec<Agg> = (0..3)
        .map(|_| Agg {
            errors: vec![Vec::new(); QS.len()],
            bounds_ok: true,
            merge_ok: true,
            ..Agg::default()
        })
        .collect();
    for dir in &runs {
        let f = File::open(format!("{dir}/input.jsonl")).expect("input.jsonl");
        let mut series: HashMap<String, Series> = HashMap::new();
        for line in BufReader::new(f).lines() {
            let line = line.expect("line");
            if !line.contains("\"sample\"") {
                continue;
            }
            let v: Value = serde_json::from_str(&line).expect("json");
            if v["kind"] != "sample" {
                continue;
            }
            let s = series.entry(v["series"].to_string()).or_default();
            let event = as_u64(&v["event_ns"]);
            let arrival = as_u64(&v["arrival_ns"]);
            if let Some(x) = v["value"].as_f64() {
                s.raw[0].push(x);
            }
            s.raw[1].push((arrival as f64 - event as f64) / 1e6);
            if let Some(p) = s.prev_event.filter(|&p| event > p) {
                s.raw[2].push((event - p) as f64 / 1e6);
            }
            if s.prev_event.is_none_or(|p| event > p) {
                s.prev_event = Some(event);
            }
        }
        for s in series.values() {
            for (k, raw) in s.raw.iter().enumerate() {
                let a = &mut aggs[k];
                let mut sk = QuantileSketch::<64>::new();
                let mut shards = [QuantileSketch::<64>::new(); 4];
                for (i, &x) in raw.iter().enumerate() {
                    sk.insert(x);
                    shards[i % 4].insert(x);
                }
                let merged = shards
                    .iter()
                    .fold(QuantileSketch::new(), |m, s| QuantileSketch::merged(&m, s));
                a.merge_ok &= merged == sk;
                let mut sorted: Vec<f64> = raw
                    .iter()
                    .copied()
                    .filter(|x| x.is_finite() && *x >= 0.0)
                    .collect();
                if sorted.is_empty() {
                    continue;
                }
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                a.series += 1;
                a.values += sorted.len() as u64;
                a.collapsed += sk.is_collapsed() as usize;
                for (qi, &q) in QS.iter().enumerate() {
                    let exact = sorted[((sorted.len() - 1) as f64 * q) as usize];
                    let est = sk.quantile(q).unwrap();
                    let (lo, hi) = sk.quantile_bounds(q).unwrap();
                    a.bounds_ok &= lo <= exact && exact <= hi;
                    // Rank inside the collapsed lowest bucket (above the zeros)?
                    let rank = ((sorted.len() - 1) as f64 * q) as u64;
                    let low = sk.bins().next().map_or(0, |b| b.1);
                    if sk.is_collapsed() && rank >= sk.zero_count() && rank < sk.zero_count() + low
                    {
                        a.in_collapsed += 1;
                        continue;
                    }
                    let err = if exact == 0.0 {
                        est.abs()
                    } else {
                        (est - exact).abs() / exact
                    };
                    a.errors[qi].push(err);
                }
            }
        }
    }
    println!("runs: {}", runs.join(" "));
    println!("| signal | series | values | collapsed sketches | quantiles in a collapsed bucket | exact inside bounds | 4-shard merge == whole | p50 err median / max | p90 | p99 | p99.9 | max |");
    println!("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |");
    for (k, a) in aggs.iter_mut().enumerate() {
        let cols: Vec<String> = a
            .errors
            .iter_mut()
            .map(|e| {
                let max = e.iter().cloned().fold(0.0, f64::max);
                format!("{:.3}% / {:.3}%", 100.0 * median(e), 100.0 * max)
            })
            .collect();
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} |",
            SIGNALS[k],
            a.series,
            a.values,
            a.collapsed,
            a.in_collapsed,
            if a.bounds_ok { "yes" } else { "NO" },
            if a.merge_ok { "yes" } else { "NO" },
            cols.join(" | ")
        );
    }
}
