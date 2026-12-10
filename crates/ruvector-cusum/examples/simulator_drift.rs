//! Run per-series CUSUM over a telemetry simulator run and score it against
//! the run's ground truth.
//!
//! The input is a directory written by the `plausibility-sim` telemetry
//! simulator (<https://github.com/adrianco/plausibility>):
//!
//! * `input.jsonl`: one JSON object per line; `{"kind":"sample", "series":..,
//!   "event_ns":.., "arrival_ns":.., ...}` lines are the observations.
//! * `truth.jsonl`: ground truth; `{"kind":"injection", "series":[..],
//!   "start_ns":.., "end_ns":.., "params":{..}}` lines say which series were
//!   degraded and when.
//!
//! For every series the example derives one signal per sample:
//!
//! * `lag`: `arrival_ns - event_ns` in milliseconds (delivery delay);
//! * `interval`: `event_ns` minus the previous sample's `event_ns`, in
//!   milliseconds (sampling interval; drops make it longer).
//!
//! Optionally the signal is averaged over fixed event-time windows
//! (`--window-s`) before it reaches the detector. Each series gets a
//! self-starting two-sided CUSUM. An injected series counts as detected when
//! an upward alarm fires inside its injection window; every other alarm (on
//! a series with no matching injection, or before the injection starts) is a
//! false alarm.
//!
//! ```text
//! cargo run --release -p ruvector-cusum --example simulator_drift -- \
//!     --signal lag RUN_DIR [RUN_DIR ...]
//! ```
//!
//! Options: `--signal lag|interval` (default lag), `--k F` (0.5), `--h F`
//! (5), `--warmup N` (60), `--min-rel-sigma F` (0.01), `--window-s F` (0 =
//! per sample).

use ruvector_cusum::{Cusum, CusumConfig, Direction};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq)]
enum Signal {
    Lag,
    Interval,
}

struct Opts {
    signal: Signal,
    cfg: CusumConfig,
    window_ns: u64,
    runs: Vec<PathBuf>,
}

fn parse_args() -> Opts {
    let mut o = Opts {
        signal: Signal::Lag,
        cfg: CusumConfig {
            warmup: 60,
            min_relative_sigma: 0.01,
            ..CusumConfig::default()
        },
        window_ns: 0,
        runs: Vec::new(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--signal" => {
                o.signal = match val().as_str() {
                    "lag" => Signal::Lag,
                    "interval" => Signal::Interval,
                    s => panic!("unknown signal {s}"),
                }
            }
            "--k" => o.cfg.k = val().parse().expect("--k"),
            "--h" => o.cfg.h = val().parse().expect("--h"),
            "--warmup" => o.cfg.warmup = val().parse().expect("--warmup"),
            "--min-rel-sigma" => o.cfg.min_relative_sigma = val().parse().expect("--min-rel-sigma"),
            "--window-s" => o.window_ns = (val().parse::<f64>().expect("--window-s") * 1e9) as u64,
            "-h" | "--help" => {
                eprintln!("usage: simulator_drift [--signal lag|interval] [--k F] [--h F] [--warmup N] [--min-rel-sigma F] [--window-s F] RUN_DIR...");
                std::process::exit(0);
            }
            _ => o.runs.push(PathBuf::from(a)),
        }
    }
    assert!(
        !o.runs.is_empty(),
        "give at least one simulator run directory"
    );
    o
}

fn lines(path: &Path) -> impl Iterator<Item = Value> {
    let f = File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    BufReader::new(f)
        .lines()
        .map(|l| l.expect("read line"))
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(&l).expect("valid JSON line"))
}

fn as_u64(v: &Value) -> u64 {
    v.as_u64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        .unwrap_or(0)
}

/// Per series: detector, window accumulator, previous event time.
struct SeriesState {
    cusum: Cusum,
    prev_event: Option<u64>,
    win_start: u64,
    win_sum: f64,
    win_n: u32,
    first_alarm_in_window: Option<u64>,
    false_alarms: u64,
}

struct Injection {
    start: u64,
    end: u64,
}

#[derive(Default)]
struct RunResult {
    label: String,
    series: usize,
    injected: usize,
    detected: usize,
    delays_s: Vec<f64>,
    false_alarms: u64,
    false_alarm_series: usize,
    series_hours: f64,
}

fn run(dir: &Path, o: &Opts) -> RunResult {
    // Ground truth: which series are injected for this signal, and when.
    let mut label = dir.file_name().unwrap().to_string_lossy().into_owned();
    let mut injections: HashMap<String, Injection> = HashMap::new();
    let mut duration_ns = 0u64;
    for v in lines(&dir.join("truth.jsonl")) {
        match v["kind"].as_str() {
            Some("meta") => {
                duration_ns = as_u64(&v["duration_ns"]);
                label = format!(
                    "{} seed {}",
                    v["scenario"].as_str().unwrap_or("?"),
                    v["seed"]
                );
            }
            Some("injection") => {
                let p = &v["params"];
                let relevant = match o.signal {
                    Signal::Lag => p.get("lag_drift_ms").is_some(),
                    Signal::Interval => p.get("drop_rate").is_some(),
                };
                if !relevant {
                    continue;
                }
                for s in v["series"].as_array().into_iter().flatten() {
                    let s = s
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| s.to_string());
                    injections.insert(
                        s,
                        Injection {
                            start: as_u64(&v["start_ns"]),
                            end: as_u64(&v["end_ns"]),
                        },
                    );
                }
            }
            _ => {}
        }
    }

    let mut states: HashMap<String, SeriesState> = HashMap::new();
    let feed = |series: &str, st: &mut SeriesState, t: u64, x: f64| {
        if let Some(a) = st.cusum.update(x) {
            match injections.get(series) {
                Some(inj) if t >= inj.start && t <= inj.end && a.direction == Direction::Up => {
                    if st.first_alarm_in_window.is_none() {
                        st.first_alarm_in_window = Some(t);
                    }
                }
                Some(inj) if t >= inj.start => {} // inside or after the injection: not a false alarm
                _ => st.false_alarms += 1,
            }
        }
    };
    for v in lines(&dir.join("input.jsonl")) {
        if v["kind"].as_str() != Some("sample") {
            continue;
        }
        let series = v["series"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| v["series"].to_string());
        let event = as_u64(&v["event_ns"]);
        let arrival = as_u64(&v["arrival_ns"]);
        let st = states.entry(series.clone()).or_insert_with(|| SeriesState {
            cusum: Cusum::new(o.cfg),
            prev_event: None,
            win_start: 0,
            win_sum: 0.0,
            win_n: 0,
            first_alarm_in_window: None,
            false_alarms: 0,
        });
        let x = match o.signal {
            Signal::Lag => Some((arrival as f64 - event as f64) / 1e6),
            Signal::Interval => {
                let d = st
                    .prev_event
                    .filter(|&p| event > p)
                    .map(|p| (event - p) as f64 / 1e6);
                if st.prev_event.is_none_or(|p| event > p) {
                    st.prev_event = Some(event);
                }
                d
            }
        };
        let Some(x) = x else { continue };
        if o.window_ns == 0 {
            feed(&series, st, event, x);
            continue;
        }
        let w = event / o.window_ns * o.window_ns;
        if st.win_n > 0 && w != st.win_start {
            let mean = st.win_sum / st.win_n as f64;
            let t = st.win_start + o.window_ns;
            st.win_sum = 0.0;
            st.win_n = 0;
            feed(&series, st, t, mean);
        }
        if st.win_n == 0 {
            st.win_start = w;
        }
        st.win_sum += x;
        st.win_n += 1;
    }

    let mut r = RunResult {
        label,
        series: states.len(),
        ..RunResult::default()
    };
    r.series_hours = states.len() as f64 * duration_ns as f64 / 3.6e12;
    for (s, st) in &states {
        r.false_alarms += st.false_alarms;
        if st.false_alarms > 0 {
            r.false_alarm_series += 1;
        }
        if let Some(inj) = injections.get(s) {
            r.injected += 1;
            if let Some(t) = st.first_alarm_in_window {
                r.detected += 1;
                r.delays_s.push((t - inj.start) as f64 / 1e9);
            }
        }
    }
    // Injected series that never produced a sample still count as missed.
    let seen: HashSet<&String> = states.keys().collect();
    r.injected += injections.keys().filter(|s| !seen.contains(s)).count();
    r
}

fn median(v: &mut [f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(v[v.len() / 2])
}

fn main() {
    let o = parse_args();
    let sig = match o.signal {
        Signal::Lag => "lag",
        Signal::Interval => "interval",
    };
    println!(
        "signal={sig} k={} h={} warmup={} min_rel_sigma={} window_s={}",
        o.cfg.k,
        o.cfg.h,
        o.cfg.warmup,
        o.cfg.min_relative_sigma,
        o.window_ns as f64 / 1e9
    );
    println!(
        "| run | series | injected | detected | median delay s | max delay s | false alarms | series with false alarms | false alarms per series-hour |"
    );
    println!("| --- | --- | --- | --- | --- | --- | --- | --- | --- |");
    for dir in &o.runs {
        let mut r = run(dir, &o);
        let max = r.delays_s.iter().cloned().fold(f64::NAN, f64::max);
        let med = median(&mut r.delays_s);
        let fmt = |x: Option<f64>| {
            x.filter(|v| v.is_finite())
                .map_or("-".into(), |v| format!("{v:.0}"))
        };
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {:.3} |",
            r.label,
            r.series,
            r.injected,
            r.detected,
            fmt(med),
            fmt(Some(max)),
            r.false_alarms,
            r.false_alarm_series,
            r.false_alarms as f64 / r.series_hours.max(f64::MIN_POSITIVE)
        );
    }
}
