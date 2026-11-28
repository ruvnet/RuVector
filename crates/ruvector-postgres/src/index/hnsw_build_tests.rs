//! Unit tests for the in-memory HNSW builder (pure Rust, no PostgreSQL).

use super::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn params() -> BuildParams {
    BuildParams {
        m: 16,
        m0: 32,
        ef_construction: 64,
        max_links_l0: 64,
        max_links_upper: 32,
        metric: DistanceMetric::Euclidean,
    }
}

fn level(rng: &mut ChaCha8Rng, m: usize) -> usize {
    let ml = 1.0 / (m as f64).ln();
    let r: f64 = rng.gen_range(f64::MIN_POSITIVE..1.0);
    ((-r.ln() * ml).floor() as usize).min(15)
}

fn data(n: usize, dims: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n)
        .map(|_| (0..dims).map(|_| rng.gen::<f32>()).collect())
        .collect()
}

fn builder(vectors: &[Vec<f32>], seed: u64) -> GraphBuilder {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut b = GraphBuilder::new(vectors[0].len(), params());
    for v in vectors {
        b.push(v, level(&mut rng, 16));
    }
    b
}

/// Same search the index scan performs: greedy descent, then a beam on layer 0.
fn search(g: &BuiltGraph, q: &[f32], k: usize, ef: usize) -> Vec<u32> {
    let d = |id: u32| distance(q, g.vector(id as usize), DistanceMetric::Euclidean);
    let mut cur = g.entry.unwrap();
    let mut cur_d = d(cur);
    for layer in (1..=g.max_layer).rev() {
        loop {
            let mut improved = false;
            for &(n, _) in g.links[cur as usize]
                .get(layer)
                .map(|v| v.as_slice())
                .unwrap_or(&[])
            {
                if d(n) < cur_d {
                    cur = n;
                    cur_d = d(n);
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
    }
    let mut seen = std::collections::HashSet::from([cur]);
    let mut cand = vec![(cur_d, cur)];
    let mut best = vec![(cur_d, cur)];
    while let Some(i) = (0..cand.len()).min_by(|&a, &b| cand[a].0.total_cmp(&cand[b].0)) {
        let (cd, c) = cand.swap_remove(i);
        if best.len() >= ef && cd > best.last().unwrap().0 {
            break;
        }
        for &(n, _) in &g.links[c as usize][0] {
            if seen.insert(n) {
                let nd = d(n);
                cand.push((nd, n));
                best.push((nd, n));
                best.sort_by(|a, b| a.0.total_cmp(&b.0));
                best.truncate(ef);
            }
        }
    }
    best.into_iter().take(k).map(|(_, n)| n).collect()
}

fn recall(g: &BuiltGraph, vectors: &[Vec<f32>], queries: &[Vec<f32>], k: usize) -> f64 {
    let mut hits = 0;
    for q in queries {
        let mut exact: Vec<(f32, u32)> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| (distance(q, v, DistanceMetric::Euclidean), i as u32))
            .collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0));
        let truth: Vec<u32> = exact.iter().take(k).map(|e| e.1).collect();
        hits += search(g, q, k, 40)
            .iter()
            .filter(|id| truth.contains(id))
            .count();
    }
    hits as f64 / (queries.len() * k) as f64
}

fn check_invariants(g: &BuiltGraph) {
    let p = params();
    // No node inserted after the first ef_construction may end up under-linked
    // (that is how a lost-link race shows up), and every node must be reachable.
    assert_eq!(g.short_layer0_nodes(p.ef_construction, p.m0), 0);
    let mut in_degree = vec![0usize; g.len()];
    for layers in &g.links {
        for &(n, _) in &layers[0] {
            in_degree[n as usize] += 1;
        }
    }
    assert!(
        in_degree.iter().all(|&d| d > 0),
        "node with no layer-0 in-links"
    );
    for (id, layers) in g.links.iter().enumerate() {
        assert_eq!(layers.len(), g.levels[id] as usize + 1);
        for (layer, list) in layers.iter().enumerate() {
            assert!(
                list.len()
                    <= if layer == 0 {
                        p.max_links_l0
                    } else {
                        p.max_links_upper
                    }
            );
            for &(n, _) in list {
                assert_ne!(n as usize, id, "self link");
                assert!((n as usize) < g.len());
                assert!(
                    g.levels[n as usize] as usize >= layer,
                    "link above target level"
                );
            }
        }
    }
    let entry = g.entry.unwrap() as usize;
    assert_eq!(g.levels[entry] as usize, g.max_layer);
    assert_eq!(
        g.levels.iter().copied().max().unwrap() as usize,
        g.max_layer
    );
}

#[test]
fn empty_build_has_no_entry() {
    let g = GraphBuilder::new(8, params())
        .build(4, || {}, || false)
        .unwrap();
    assert_eq!(g.len(), 0);
    assert!(g.entry.is_none());
}

#[test]
fn single_vector_is_the_entry_point() {
    let mut b = GraphBuilder::new(3, params());
    b.push(&[1.0, 2.0, 3.0], 2);
    let g = b.build(4, || {}, || false).unwrap();
    assert_eq!(g.entry, Some(0));
    assert_eq!(g.max_layer, 2);
    assert!(g.links[0].iter().all(|l| l.is_empty()));
}

#[test]
fn serial_build_reaches_high_recall() {
    let vectors = data(3000, 24, 1);
    let queries = data(50, 24, 2);
    let g = builder(&vectors, 3).build(1, || {}, || false).unwrap();
    check_invariants(&g);
    let r = recall(&g, &vectors, &queries, 10);
    assert!(r > 0.95, "recall {r}");
}

#[test]
fn parallel_build_matches_serial_recall() {
    let vectors = data(3000, 24, 4);
    let queries = data(50, 24, 5);
    let serial = recall(
        &builder(&vectors, 6).build(1, || {}, || false).unwrap(),
        &vectors,
        &queries,
        10,
    );
    let g = builder(&vectors, 6).build(8, || {}, || false).unwrap();
    check_invariants(&g);
    let parallel = recall(&g, &vectors, &queries, 10);
    assert!(
        parallel >= serial - 0.005,
        "serial {serial} parallel {parallel}"
    );
}

#[test]
fn on_spawned_runs_once() {
    let vectors = data(200, 4, 7);
    let mut calls = 0;
    builder(&vectors, 8)
        .build(4, || calls += 1, || false)
        .unwrap();
    assert_eq!(calls, 1);
}

#[test]
fn abort_stops_the_build() {
    let vectors = data(2000, 8, 9);
    let err = builder(&vectors, 10).build(4, || {}, || true).err();
    assert_eq!(err, Some(BuildError::Aborted));
}

#[test]
fn memory_estimate_grows_with_level_and_dims() {
    let mut b = GraphBuilder::new(128, params());
    assert_eq!(b.estimated_bytes(), 0);
    assert!(b.node_bytes(3) > b.node_bytes(0));
    b.push(&vec![0.0; 128], 0);
    assert_eq!(b.estimated_bytes(), b.node_bytes(0));
    assert!(b.node_bytes(0) >= 128 * 4 + 64 * 8);
}

#[test]
#[should_panic]
fn wrong_dimension_is_rejected() {
    let mut b = GraphBuilder::new(3, params());
    b.push(&[1.0, 2.0], 0);
}

#[test]
fn many_threads_lose_no_links() {
    // Small dims keep inserts fast so threads overlap as much as possible.
    let vectors = data(8000, 8, 11);
    for seed in 0..3 {
        let g = builder(&vectors, 12 + seed)
            .build(16, || {}, || false)
            .unwrap();
        check_invariants(&g);
    }
}
