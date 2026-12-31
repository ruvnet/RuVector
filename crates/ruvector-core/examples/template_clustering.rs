//! Near-duplicate log template clustering: `HashEmbedding` vs `NgramHashEmbedding`.
//!
//! Generates a labelled set of realistic error and alert lines from a handful
//! of templates with variable fields (ids, numbers, hosts, durations), with a
//! fixed seed, and measures with an HNSW-indexed `VectorDB` (cosine):
//!
//! - nearest-neighbour accuracy: the nearest other line has the same template;
//! - precision@10 of the ten nearest other lines;
//! - online threshold clustering, as a log pipeline does it (each line joins
//!   the cluster of its nearest earlier line if within cosine distance `tau`,
//!   else starts a new one): pairwise precision, recall and F1 against the
//!   template labels, at the best `tau` of a sweep for each embedder;
//! - single-threaded embedding throughput.
//!
//! Run with:
//! ```bash
//! cargo run --release -p ruvector-core --example template_clustering
//! ```

use ruvector_core::embeddings::{EmbeddingProvider, HashEmbedding, NgramHashEmbedding};
use ruvector_core::types::{DbOptions, DistanceMetric, HnswConfig, SearchQuery, VectorEntry};
use ruvector_core::VectorDB;
use std::time::Instant;

const SEED: u64 = 42;
const LINES_PER_TEMPLATE: usize = 40;
const DIM: usize = 256;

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

fn new_db(n: usize) -> VectorDB {
    VectorDB::new(DbOptions {
        dimensions: DIM,
        distance_metric: DistanceMetric::Cosine,
        storage_path: "memory://template-clustering".into(),
        hnsw_config: Some(HnswConfig {
            m: 16,
            ef_construction: 200,
            ef_search: 100,
            max_elements: n.max(16),
        }),
        quantization: None,
    })
    .expect("in-memory HNSW vector store")
}

fn insert(db: &VectorDB, i: usize, v: &[f32]) {
    db.insert(VectorEntry {
        id: Some(i.to_string()),
        vector: v.to_vec(),
        metadata: None,
    })
    .expect("insert");
}

fn search(db: &VectorDB, v: &[f32], k: usize) -> Vec<(usize, f32)> {
    db.search(SearchQuery {
        vector: v.to_vec(),
        k,
        filter: None,
        ef_search: None,
    })
    .expect("search")
    .into_iter()
    .map(|r| (r.id.parse().unwrap(), r.score))
    .collect()
}

struct Clustering {
    tau: f32,
    precision: f64,
    recall: f64,
    f1: f64,
    clusters: usize,
}

/// Online clustering over HNSW, then pairwise precision and recall.
fn cluster(labels: &[usize], vs: &[Vec<f32>], tau: f32) -> Clustering {
    let db = new_db(vs.len());
    let mut assign = vec![0usize; vs.len()];
    let mut clusters = 0;
    for (i, v) in vs.iter().enumerate() {
        assign[i] = match search(&db, v, 1).first() {
            Some(&(j, d)) if d <= tau => assign[j],
            _ => {
                clusters += 1;
                clusters - 1
            }
        };
        insert(&db, i, v);
    }
    let (mut tp, mut fp, mut fn_) = (0u64, 0u64, 0u64);
    for i in 0..vs.len() {
        for j in i + 1..vs.len() {
            match (assign[i] == assign[j], labels[i] == labels[j]) {
                (true, true) => tp += 1,
                (true, false) => fp += 1,
                (false, true) => fn_ += 1,
                _ => {}
            }
        }
    }
    let precision = tp as f64 / (tp + fp).max(1) as f64;
    let recall = tp as f64 / (tp + fn_).max(1) as f64;
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    Clustering {
        tau,
        precision,
        recall,
        f1,
        clusters,
    }
}

fn evaluate(name: &str, p: &dyn EmbeddingProvider, lines: &[(usize, String)]) -> Vec<Clustering> {
    let labels: Vec<usize> = lines.iter().map(|(l, _)| *l).collect();
    let texts: Vec<&str> = lines.iter().map(|(_, t)| t.as_str()).collect();

    // Throughput: embed the whole set repeatedly, single thread.
    let bytes: usize = texts.iter().map(|t| t.len()).sum();
    let reps = 50;
    let start = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..reps {
        for t in &texts {
            sink += p.embed_passage(t).unwrap()[0];
        }
    }
    let secs = start.elapsed().as_secs_f64();
    std::hint::black_box(sink);
    let lines_per_s = (reps * texts.len()) as f64 / secs;
    let mb_per_s = (reps * bytes) as f64 / secs / 1e6;

    let vs: Vec<Vec<f32>> = texts.iter().map(|t| p.embed_passage(t).unwrap()).collect();

    // Nearest-neighbour accuracy and precision@10 through HNSW.
    let db = new_db(vs.len());
    for (i, v) in vs.iter().enumerate() {
        insert(&db, i, v);
    }
    let (mut nn_hits, mut p10_hits) = (0usize, 0usize);
    for (i, v) in vs.iter().enumerate() {
        let near: Vec<(usize, f32)> = search(&db, v, 11)
            .into_iter()
            .filter(|&(j, _)| j != i)
            .take(10)
            .collect();
        if near.first().is_some_and(|&(j, _)| labels[j] == labels[i]) {
            nn_hits += 1;
        }
        p10_hits += near
            .iter()
            .filter(|&&(j, _)| labels[j] == labels[i])
            .count();
    }
    let nn_acc = nn_hits as f64 / vs.len() as f64;
    let p10 = p10_hits as f64 / (10 * vs.len()) as f64;

    let sweep: Vec<Clustering> = (1..=40)
        .map(|k| cluster(&labels, &vs, k as f32 * 0.025))
        .collect();
    let best = sweep
        .iter()
        .max_by(|a, b| a.f1.partial_cmp(&b.f1).unwrap())
        .unwrap();

    println!(
        "| {name} | {nn_acc:.3} | {p10:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {} | {:.0} | {:.1} |",
        best.tau, best.precision, best.recall, best.f1, best.clusters, lines_per_s, mb_per_s
    );
    sweep
}

fn main() {
    let lines = dataset();
    println!(
        "{} lines, {} templates x {}, seed {SEED}, {DIM} dimensions, HNSW (M 16, ef 200/100), cosine\n",
        lines.len(),
        TEMPLATES.len(),
        LINES_PER_TEMPLATE
    );
    for (l, t) in lines.iter().take(6) {
        println!("  [{}] {t}", TEMPLATES[*l].0);
    }
    println!();
    println!(
        "| embedder | NN@1 accuracy | precision@10 | best tau | pair precision | pair recall | pair F1 | clusters (true {}) | lines/s | MB/s |",
        TEMPLATES.len()
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let hash = evaluate("HashEmbedding", &HashEmbedding::new(DIM), &lines);
    let ngram = evaluate("NgramHashEmbedding", &NgramHashEmbedding::new(DIM), &lines);

    // How forgiving each embedder is of the threshold choice.
    println!("\n| tau | HashEmbedding F1 (clusters) | NgramHashEmbedding F1 (clusters) |");
    println!("|---|---|---|");
    for (h, n) in hash.iter().zip(&ngram).filter(|(h, _)| {
        let k = (h.tau / 0.025).round() as i32;
        [1, 2, 4, 8, 12, 16, 20].contains(&k)
    }) {
        println!(
            "| {:.3} | {:.3} ({}) | {:.3} ({}) |",
            h.tau, h.f1, h.clusters, n.f1, n.clusters
        );
    }
}
