//! Pattern-store growth under repeated background extraction.
//!
//! Each background cycle calls `ReasoningBank::extract_patterns`, which
//! re-clusters the stored trajectory window and inserts the resulting
//! centroids as new patterns. This example runs many cycles over a fixed set
//! of trajectories and reports how many patterns are held, how many of them
//! are near-duplicates of an earlier pattern, and roughly how much memory the
//! centroids take (each centroid is stored in the pattern map and in the
//! pattern index).
//!
//! Run with:
//!
//! ```text
//! cargo run --release -p ruvector-sona --example pattern_growth -- 1000
//! ```

use ruvector_sona::engine::SonaEngineBuilder;
use ruvector_sona::{LearnedPattern, PatternConfig, QueryTrajectory, ReasoningBank};

const DIM: usize = 32;
const GROUPS: usize = 4;

/// A fixed embedding for trajectory `i`: one of `GROUPS` directions plus a
/// small, deterministic offset.
fn embedding(i: usize) -> Vec<f32> {
    let mut e = vec![0.0f32; DIM];
    e[i % GROUPS] = 1.0;
    e[GROUPS + (i % (DIM - GROUPS))] = 0.05 * ((i / GROUPS) as f32 + 1.0);
    e
}

/// Patterns whose centroid has cosine similarity above 0.999 with a pattern
/// that has a lower ID.
fn near_duplicates(patterns: &[LearnedPattern]) -> usize {
    let mut sorted: Vec<&LearnedPattern> = patterns.iter().collect();
    sorted.sort_by_key(|p| p.id);
    let mut kept: Vec<&LearnedPattern> = Vec::new();
    let mut dups = 0;
    for p in sorted {
        if kept.iter().any(|k| k.similarity(&p.centroid) > 0.999) {
            dups += 1;
        } else {
            kept.push(p);
        }
    }
    dups
}

/// Approximate bytes held for patterns: the struct, plus its centroid twice
/// (once in the pattern map and once in the pattern index).
fn approx_bytes(patterns: &[LearnedPattern]) -> usize {
    patterns
        .iter()
        .map(|p| std::mem::size_of::<LearnedPattern>() + 2 * p.centroid.len() * 4)
        .sum()
}

fn report(label: &str, cycle: usize, patterns: &[LearnedPattern]) {
    println!(
        "{label:<14} cycle {cycle:>5}: patterns {:>6}, near-duplicates {:>6}, ~{:>8} KiB",
        patterns.len(),
        near_duplicates(patterns),
        approx_bytes(patterns) / 1024
    );
}

fn main() {
    let cycles: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000);
    let checkpoints = |c: usize| c == 1 || c == 10 || c % (cycles / 4).max(1) == 0;

    // 1. ReasoningBank directly: a fixed window of 64 trajectories, then
    //    `extract_patterns` once per cycle, as `BackgroundLoop::run_cycle` does.
    let mut bank = ReasoningBank::new(PatternConfig {
        embedding_dim: DIM,
        ..Default::default()
    });
    for i in 0..64 {
        let mut t = QueryTrajectory::new(i as u64, embedding(i));
        t.finalize(0.8, 1000);
        bank.add_trajectory(&t);
    }
    for c in 1..=cycles {
        bank.extract_patterns();
        if checkpoints(c) {
            report("ReasoningBank", c, &bank.get_all_patterns());
        }
    }

    // 2. SonaEngine: the same 8 trajectories resubmitted before each forced
    //    background cycle.
    let engine = SonaEngineBuilder::new()
        .hidden_dim(DIM)
        .pattern_clusters(8)
        .build();
    for c in 1..=cycles {
        for i in 0..8 {
            let b = engine.begin_trajectory(embedding(i));
            engine.end_trajectory(b, 0.8);
        }
        engine.force_learn();
        if checkpoints(c) {
            report("SonaEngine", c, &engine.get_all_patterns());
        }
    }
}
