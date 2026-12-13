//! Online template mining accuracy and throughput on labelled log lines.
//!
//! Generates a labelled stream of realistic error and alert lines from 16
//! templates with variable fields (ids, numbers, hosts, durations), with a
//! fixed seed. Two of the templates are the plausibility telemetry
//! simulator's (github.com/adrianco/plausibility,
//! `crates/plausibility-sim/src/catalog.rs`), and several pairs are
//! deliberate near-misses that share most words. It is the same data set as
//! `ruvector-core`'s `template_clustering` example, so the numbers compare
//! with the embedding-based clustering there.
//!
//! Each line is added to a `Drain` once, in stream order, and keeps the
//! cluster it joined. Reported against the template labels:
//!
//! - clusters found (16 true);
//! - pairwise precision, recall and F1 (pairs of lines in the same cluster
//!   versus pairs with the same template);
//! - grouping accuracy, the Loghub log-parsing benchmark metric: the share
//!   of lines whose cluster holds exactly the lines of their template;
//! - single-threaded throughput on a longer stream.
//!
//! Run with:
//! ```bash
//! cargo run --release -p ruvector-drain --example template_mining
//! ```

use ruvector_drain::{ClusterId, Drain, DrainConfig};
use std::collections::HashMap;
use std::time::Instant;

const SEED: u64 = 42;
const LINES_PER_TEMPLATE: usize = 40;

/// SplitMix64: a fixed-seed generator, so the data set is reproducible
/// without a `rand` dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }
    fn pick<'a>(&mut self, xs: &[&'a str]) -> &'a str {
        xs[self.below(xs.len() as u64) as usize]
    }
    fn hex(&mut self, n: usize) -> String {
        (0..n)
            .map(|_| char::from_digit(self.below(16) as u32, 16).unwrap())
            .collect()
    }
}

const SERVICES: &[&str] = &[
    "api",
    "fraud",
    "payment",
    "checkout",
    "ledger",
    "auth",
    "search",
    "inventory",
];
const ZONES: &[&str] = &["a", "b", "c"];
const TABLES: &[&str] = &[
    "orders",
    "accounts",
    "payments",
    "sessions",
    "ledger_entries",
];
const TOPICS: &[&str] = &["payments.v2", "audit-log", "orders", "fraud-signals"];
const ROUTES: &[&str] = &["orders", "payments", "users/me", "search", "quotes"];

fn host(r: &mut Rng) -> String {
    match r.below(3) {
        0 => format!(
            "ip-10-{}-{}-{}.ec2.internal",
            r.below(8),
            r.below(256),
            r.below(256)
        ),
        1 => format!("node-{}.prod-{}", r.range(1, 64), r.pick(ZONES)),
        _ => format!("{}-{}.svc.cluster.local", r.pick(SERVICES), r.below(10)),
    }
}

fn ip(r: &mut Rng) -> String {
    format!("10.{}.{}.{}", r.below(8), r.below(256), r.below(256))
}

fn pod(r: &mut Rng) -> String {
    format!("{}-{}-{}", r.pick(SERVICES), r.hex(10), r.hex(5))
}

fn uuid(r: &mut Rng) -> String {
    format!(
        "{}-{}-{}-{}-{}",
        r.hex(8),
        r.hex(4),
        r.hex(4),
        r.hex(4),
        r.hex(12)
    )
}

/// Line generators, one per template. The first two are the two templates
/// of the plausibility simulator (`LOG_TEMPLATES` in
/// github.com/adrianco/plausibility crates/plausibility-sim/src/catalog.rs),
/// with its `<component>-<zone>-<id>` callee. Several pairs are deliberate
/// near-misses that share most words but are different templates.
type Gen = fn(&mut Rng) -> String;
const TEMPLATES: &[(&str, Gen)] = &[
    ("sim.timeout", |r| {
        format!(
            "upstream timeout after {} ms calling {}-{}-{}",
            r.range(100, 30_000),
            r.pick(SERVICES),
            r.pick(ZONES),
            r.hex(5)
        )
    }),
    ("sim.error_5xx", |r| {
        format!("request failed with status {}", r.range(500, 504))
    }),
    ("error_5xx_retries", |r| {
        format!(
            "request failed with status {} after {} retries calling {}",
            r.range(500, 504),
            r.range(1, 5),
            r.pick(SERVICES)
        )
    }),
    ("conn_refused", |r| {
        format!("connection refused to {}:{}", ip(r), r.range(1024, 65535))
    }),
    ("conn_reset", |r| {
        format!(
            "connection reset by peer {}:{}",
            ip(r),
            r.range(1024, 65535)
        )
    }),
    ("oom", |r| {
        format!(
            "pod {} OOMKilled: memory limit {}Mi exceeded",
            pod(r),
            r.range(1, 16) * 256
        )
    }),
    ("crashloop", |r| {
        format!(
            "pod {} restarted {} times in {}m (CrashLoopBackOff)",
            pod(r),
            r.range(3, 40),
            r.range(5, 60)
        )
    }),
    ("disk_alert", |r| {
        format!(
            "ALERT disk usage on {} at {}% exceeds threshold {}%",
            host(r),
            r.range(81, 99),
            r.range(70, 80)
        )
    }),
    ("cpu_alert", |r| {
        format!(
            "ALERT cpu usage on {} at {}% exceeds threshold {}%",
            host(r),
            r.range(81, 99),
            r.range(70, 80)
        )
    }),
    ("tls_expired", |r| {
        format!(
            "TLS handshake with {}:443 failed: certificate expired {} days ago",
            host(r),
            r.range(1, 90)
        )
    }),
    ("login_failed", |r| {
        format!(
            "user {} login failed: invalid password (attempt {})",
            uuid(r),
            r.range(1, 9)
        )
    }),
    ("slow_query", |r| {
        format!(
            "slow query took {}ms: SELECT * FROM {} WHERE id = {}",
            r.range(500, 20_000),
            r.pick(TABLES),
            r.range(1, 9_999_999)
        )
    }),
    ("kafka_lag", |r| {
        format!(
            "kafka consumer group {}-consumer lag {} on partition {} of topic {}",
            r.pick(SERVICES),
            r.range(1_000, 900_000),
            r.below(32),
            r.pick(TOPICS)
        )
    }),
    ("health_check", |r| {
        format!(
            "health check http://{}:{}/healthz returned {} in {}ms",
            host(r),
            r.range(8000, 8099),
            r.pick(&["500", "502", "503", "504"]),
            r.range(1, 5000)
        )
    }),
    ("gc_pause", |r| {
        let max = r.range(2, 16) * 1024;
        format!(
            "GC pause {}ms on {} heap {}MB/{}MB",
            r.range(50, 4000),
            host(r),
            r.range(max / 2, max),
            max
        )
    }),
    ("rate_limit", |r| {
        format!(
            "rate limit exceeded for api key {} on route /v1/{}",
            r.hex(32),
            r.pick(ROUTES)
        )
    }),
];

fn dataset() -> Vec<(usize, String)> {
    let mut r = Rng(SEED);
    let mut lines = Vec::new();
    for _ in 0..LINES_PER_TEMPLATE {
        for (label, (_, gen)) in TEMPLATES.iter().enumerate() {
            lines.push((label, gen(&mut r)));
        }
    }
    // Fisher-Yates with the same generator: a fixed, interleaved stream.
    for i in (1..lines.len()).rev() {
        let j = r.below(i as u64 + 1) as usize;
        lines.swap(i, j);
    }
    lines
}

fn pairs(n: usize) -> u64 {
    (n as u64) * (n as u64).saturating_sub(1) / 2
}

struct Score {
    clusters: usize,
    precision: f64,
    recall: f64,
    f1: f64,
    grouping_accuracy: f64,
}

fn score(labels: &[usize], assigned: &[ClusterId]) -> Score {
    let mut joint: HashMap<(ClusterId, usize), usize> = HashMap::new();
    let mut by_cluster: HashMap<ClusterId, usize> = HashMap::new();
    let mut by_label: HashMap<usize, usize> = HashMap::new();
    for (&l, &c) in labels.iter().zip(assigned) {
        *joint.entry((c, l)).or_default() += 1;
        *by_cluster.entry(c).or_default() += 1;
        *by_label.entry(l).or_default() += 1;
    }
    let tp: u64 = joint.values().map(|&n| pairs(n)).sum();
    let predicted: u64 = by_cluster.values().map(|&n| pairs(n)).sum();
    let actual: u64 = by_label.values().map(|&n| pairs(n)).sum();
    let precision = tp as f64 / predicted.max(1) as f64;
    let recall = tp as f64 / actual.max(1) as f64;
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    let exact: usize = joint
        .iter()
        .filter(|((c, l), &n)| n == by_cluster[c] && n == by_label[l])
        .map(|(_, &n)| n)
        .sum();
    Score {
        clusters: by_cluster.len(),
        precision,
        recall,
        f1,
        grouping_accuracy: exact as f64 / labels.len() as f64,
    }
}

fn run(config: DrainConfig, lines: &[(usize, String)]) -> Score {
    let mut drain = Drain::new(config);
    let assigned: Vec<ClusterId> = lines.iter().map(|(_, l)| drain.add(l).cluster_id).collect();
    let labels: Vec<usize> = lines.iter().map(|(l, _)| *l).collect();
    score(&labels, &assigned)
}

fn main() {
    let lines = dataset();
    println!(
        "{} lines, {} templates, seed {}\n",
        lines.len(),
        TEMPLATES.len(),
        SEED
    );
    println!("| depth | sim_threshold | clusters (true 16) | pair precision | pair recall | pair F1 | grouping accuracy |");
    println!("| --- | --- | --- | --- | --- | --- | --- |");
    for depth in [3, 4, 5] {
        for sim_threshold in [0.3, 0.4, 0.5, 0.6, 0.7] {
            let s = run(
                DrainConfig {
                    depth,
                    sim_threshold,
                    ..DrainConfig::default()
                },
                &lines,
            );
            println!(
                "| {depth} | {sim_threshold:.1} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
                s.clusters, s.precision, s.recall, s.f1, s.grouping_accuracy
            );
        }
    }

    let mut drain = Drain::new(DrainConfig::default());
    println!("\nTemplates at the defaults (depth 4, sim_threshold 0.4):\n");
    for (_, l) in &lines {
        drain.add(l);
    }
    for c in drain.clusters() {
        println!("{:>4}  {}", c.size(), c.template());
    }

    // Throughput: 100 copies of the stream (64 000 lines) through one miner.
    let stream: Vec<&str> = (0..100)
        .flat_map(|_| lines.iter().map(|(_, l)| l.as_str()))
        .collect();
    let bytes: usize = stream.iter().map(|l| l.len()).sum();
    let mut drain = Drain::new(DrainConfig::default());
    let t = Instant::now();
    for l in &stream {
        drain.add(l);
    }
    let s = t.elapsed().as_secs_f64();
    println!(
        "\nThroughput (defaults, one thread): {:.0} lines/s, {:.1} MB/s over {} lines; {} clusters",
        stream.len() as f64 / s,
        bytes as f64 / s / 1e6,
        stream.len(),
        drain.len()
    );
}
