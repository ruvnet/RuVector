//! Vamana graph construction with α-robust pruning
//!
//! Parallel batched construction (ParlayANN-style prefix-doubling batches in Pass 1 +
//! batched α-refinement in Pass 2) with thread-local reusable search scratch, software
//! prefetching, and full expanded-path (`V ∪ N_out(p)`) pruning.

use crate::distance::{
    l2_squared, pq_asymmetric_distance, prefetch_vector, FlatVectors, VisitedSet,
};
use crate::error::{DiskAnnError, Result};
use rand::seq::SliceRandom;
use rand::Rng;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Initial fully-connected seed subgraph size (including the medoid) so early batches
/// traverse a multi-directional geometric skeleton rather than an isolated single node.
const INITIAL_SEED_NODES: usize = 128;

/// Upper bound on parallel insertion/refinement batch size.
const MAX_BUILD_BATCH: usize = 16_384;

fn is_tombstoned(tombstones: &[u64], node: usize) -> bool {
    tombstones
        .get(node / 64)
        .is_some_and(|word| word & (1u64 << (node % 64)) != 0)
}

#[derive(Clone, Copy)]
struct Candidate {
    id: u32,
    distance: f32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance.total_cmp(&other.distance) == Ordering::Equal && self.id == other.id
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| other.id.cmp(&self.id))
    }
}

#[derive(Clone, Copy)]
struct MaxCandidate {
    id: u32,
    distance: f32,
}
impl PartialEq for MaxCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance.total_cmp(&other.distance) == Ordering::Equal && self.id == other.id
    }
}
impl Eq for MaxCandidate {}
impl PartialOrd for MaxCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Thread-local scratch reused across nodes within a Rayon worker during `build`.
struct BuildScratch {
    generation: u32,
    visited_gens: Vec<u32>,
    candidates: BinaryHeap<Candidate>,
    best: BinaryHeap<MaxCandidate>,
    prune_cands: Vec<(u32, f32)>,
    unvisited: Vec<u32>,
}

impl BuildScratch {
    fn new(n: usize, beam_width: usize, max_degree: usize) -> Self {
        Self {
            generation: 1,
            visited_gens: vec![0u32; n],
            candidates: BinaryHeap::with_capacity(beam_width * 2),
            best: BinaryHeap::with_capacity(beam_width + 1),
            prune_cands: Vec::with_capacity(beam_width * 2 + max_degree),
            unvisited: Vec::with_capacity(max_degree * 2),
        }
    }

    #[inline]
    fn reset(&mut self) {
        if self.generation == u32::MAX {
            self.visited_gens.fill(0);
            self.generation = 1;
        } else {
            self.generation += 1;
        }
        self.candidates.clear();
        self.best.clear();
        self.prune_cands.clear();
    }

    #[inline]
    fn visit(&mut self, id: u32) -> bool {
        let slot = &mut self.visited_gens[id as usize];
        if *slot == self.generation {
            false
        } else {
            *slot = self.generation;
            true
        }
    }

    #[inline]
    fn is_visited(&self, id: u32) -> bool {
        self.visited_gens[id as usize] == self.generation
    }
}

/// Vamana graph with bounded out-degree
pub struct VamanaGraph {
    pub neighbors: Vec<Vec<u32>>,
    pub medoid: u32,
    pub max_degree: usize,
    pub build_beam: usize,
    pub alpha: f32,
}

impl VamanaGraph {
    pub fn new(n: usize, max_degree: usize, build_beam: usize, alpha: f32) -> Self {
        Self {
            neighbors: vec![Vec::new(); n],
            medoid: 0,
            max_degree,
            build_beam,
            alpha,
        }
    }

    /// Parse the `graph.bin` adjacency written by `DiskAnnIndex::save` for an
    /// index of `n` vectors.
    pub fn from_bytes(
        bytes: &[u8],
        n: usize,
        max_degree: usize,
        build_beam: usize,
        alpha: f32,
    ) -> Result<Self> {
        let corrupt = |what: &str| DiskAnnError::Serialization(format!("graph.bin: {what}"));
        let read_u32 = |offset: usize| -> Result<u32> {
            offset
                .checked_add(4)
                .and_then(|end| bytes.get(offset..end))
                .map(|b| u32::from_le_bytes(b.try_into().expect("4-byte slice")))
                .ok_or_else(|| corrupt("truncated adjacency list"))
        };
        if bytes.len() < 16 {
            return Err(corrupt("shorter than its 16-byte header"));
        }
        let medoid = u64::from_le_bytes(bytes[0..8].try_into().expect("8-byte slice"));
        let graph_n = u64::from_le_bytes(bytes[8..16].try_into().expect("8-byte slice"));
        if graph_n != n as u64 {
            return Err(corrupt(&format!(
                "node count {graph_n} does not match vector count {n}"
            )));
        }
        if medoid >= n as u64 {
            return Err(corrupt(&format!(
                "medoid {medoid} out of range for {n} nodes"
            )));
        }

        let mut neighbors = Vec::with_capacity(n);
        let mut offset = 16usize;
        for _ in 0..n {
            let deg = read_u32(offset)? as usize;
            offset += 4;
            if deg > (bytes.len() - offset) / 4 {
                return Err(corrupt("degree exceeds remaining file length"));
            }
            let mut nbrs = Vec::with_capacity(deg);
            for _ in 0..deg {
                let nbr = read_u32(offset)?;
                offset += 4;
                if nbr as usize >= n {
                    return Err(corrupt(&format!(
                        "neighbor id {nbr} out of range for {n} nodes"
                    )));
                }
                nbrs.push(nbr);
            }
            neighbors.push(nbrs);
        }
        if offset != bytes.len() {
            return Err(corrupt("trailing bytes after adjacency lists"));
        }

        Ok(Self {
            neighbors,
            medoid: medoid as u32,
            max_degree,
            build_beam,
            alpha,
        })
    }

    /// Build the Vamana graph over flat vector storage
    pub fn build(&mut self, vectors: &FlatVectors) -> Result<()> {
        self.build_with_rng(vectors, &mut rand::thread_rng())
    }

    /// Build the Vamana graph using a caller-provided random-number generator.
    ///
    /// Deterministic for a given seeded `rng` regardless of Rayon thread count.
    pub fn build_with_rng<R: Rng + ?Sized>(
        &mut self,
        vectors: &FlatVectors,
        rng: &mut R,
    ) -> Result<()> {
        let n = vectors.len();
        if n == 0 {
            return Err(DiskAnnError::Empty);
        }

        self.neighbors = (0..n).map(|_| Vec::new()).collect();
        self.medoid = self.find_medoid_parallel(vectors);
        if n == 1 || self.max_degree == 0 {
            return Ok(());
        }

        let mut non_medoid: Vec<u32> = (0..n as u32).filter(|&i| i != self.medoid).collect();
        non_medoid.shuffle(rng);

        let slack_degree = ((self.max_degree * 13) / 10).max(self.max_degree + 4);
        let pass1_alpha = if self.alpha > 1.0 { 1.0 } else { self.alpha };

        // Bootstrap a small multi-directional seed graph containing `medoid` + the first
        // random landmarks so subsequent parallel batches have long-range entry edges.
        let seed_extra = (INITIAL_SEED_NODES - 1).min(non_medoid.len());
        let mut seed_nodes = Vec::with_capacity(1 + seed_extra);
        seed_nodes.push(self.medoid);
        seed_nodes.extend_from_slice(&non_medoid[..seed_extra]);

        let seed_adj: Vec<Vec<u32>> = seed_nodes
            .par_iter()
            .map(|&node| {
                self.robust_prune_with_limit(
                    vectors,
                    node,
                    &seed_nodes,
                    pass1_alpha,
                    self.max_degree,
                )
            })
            .collect();
        for (&node, adj) in seed_nodes.iter().zip(seed_adj) {
            self.neighbors[node as usize] = adj;
        }

        // Pass 1: prefix-doubling parallel batched Vamana insertion.
        let remaining = &non_medoid[seed_extra..];
        let mut inserted = seed_nodes.len();
        let mut cursor = 0usize;
        let mut batch_cap = INITIAL_SEED_NODES;
        let mut back_edges: Vec<(u32, u32)> = Vec::new();

        while cursor < remaining.len() {
            let max_step = (inserted / 2).max(INITIAL_SEED_NODES).min(MAX_BUILD_BATCH);
            let step = batch_cap.min(max_step).min(remaining.len() - cursor);
            let batch = &remaining[cursor..cursor + step];

            self.process_batch(vectors, batch, pass1_alpha, slack_degree, &mut back_edges);

            cursor += step;
            inserted += step;
            batch_cap = (batch_cap * 2).min(MAX_BUILD_BATCH);
        }

        // Pass 2: parallel α-robust refinement across the full graph.
        if self.alpha > 1.0 {
            let mut pass2_order: Vec<u32> = (0..n as u32).collect();
            pass2_order.shuffle(rng);
            for batch in pass2_order.chunks(MAX_BUILD_BATCH) {
                self.process_batch(vectors, batch, self.alpha, slack_degree, &mut back_edges);
            }
        }

        // Enforce strict `max_degree` bound on any node holding temporary slack edges.
        let final_alpha = self.alpha;
        let max_deg = self.max_degree;
        let overflowed: Vec<(usize, Vec<u32>)> = self
            .neighbors
            .par_iter()
            .enumerate()
            .filter_map(|(idx, nbrs)| {
                if nbrs.len() > max_deg {
                    Some((
                        idx,
                        self.robust_prune_with_limit(
                            vectors,
                            idx as u32,
                            nbrs,
                            final_alpha,
                            max_deg,
                        ),
                    ))
                } else {
                    None
                }
            })
            .collect();
        for (idx, pruned) in overflowed {
            self.neighbors[idx] = pruned;
        }

        Ok(())
    }

    fn process_batch(
        &mut self,
        vectors: &FlatVectors,
        batch: &[u32],
        alpha: f32,
        slack_degree: usize,
        back_edges: &mut Vec<(u32, u32)>,
    ) {
        let n = vectors.len();
        let beam = self.build_beam.max(self.max_degree);
        let max_deg = self.max_degree;
        let chunk_len = (batch.len() / (rayon::current_num_threads() * 4).max(1)).max(16);

        // Phase 1: read-only parallel greedy search + forward α-robust prune.
        let mut fwd_lists: Vec<Vec<u32>> = vec![Vec::new(); batch.len()];
        batch
            .par_chunks(chunk_len)
            .zip(fwd_lists.par_chunks_mut(chunk_len))
            .for_each(|(nodes, outs)| {
                let mut scratch = BuildScratch::new(n, beam, max_deg);
                for (&node, out_slot) in nodes.iter().zip(outs.iter_mut()) {
                    self.greedy_search_build(vectors, node, beam, &mut scratch);
                    let node_vec = vectors.get(node as usize);
                    for &existing in &self.neighbors[node as usize] {
                        if existing != node && !scratch.is_visited(existing) {
                            scratch.visit(existing);
                            let d = l2_squared(vectors.get(existing as usize), node_vec);
                            scratch.prune_cands.push((existing, d));
                        }
                    }
                    *out_slot = Self::robust_prune_scored(
                        vectors,
                        node,
                        &mut scratch.prune_cands,
                        alpha,
                        max_deg,
                    );
                }
            });

        // Phase 2: install forward edges and group directed backward edges by target.
        back_edges.clear();
        back_edges.reserve(batch.len() * (max_deg / 2).max(1));
        for (&node, pruned) in batch.iter().zip(fwd_lists) {
            for &target in &pruned {
                back_edges.push((target, node));
            }
            self.neighbors[node as usize] = pruned;
        }

        if back_edges.len() >= 16_384 {
            back_edges.par_sort_unstable();
        } else {
            back_edges.sort_unstable();
        }
        back_edges.dedup();

        // Phase 3: apply non-overflowing backward edges directly; prune overflows in parallel.
        let mut overflows: Vec<(u32, usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < back_edges.len() {
            let target = back_edges[i].0;
            let start = i;
            i += 1;
            while i < back_edges.len() && back_edges[i].0 == target {
                i += 1;
            }
            let end = i;
            let adj = &mut self.neighbors[target as usize];
            if adj.len() + (end - start) <= slack_degree {
                for &(_, src) in &back_edges[start..end] {
                    if src != target && !adj.contains(&src) {
                        adj.push(src);
                    }
                }
            } else {
                overflows.push((target, start, end));
            }
        }

        if !overflows.is_empty() {
            let edges_ref: &[(u32, u32)] = back_edges;
            let repruned: Vec<(u32, Vec<u32>)> = overflows
                .into_par_iter()
                .map(|(target, start, end)| {
                    let existing = &self.neighbors[target as usize];
                    let mut combined = Vec::with_capacity(existing.len() + (end - start));
                    combined.extend_from_slice(existing);
                    for &(_, src) in &edges_ref[start..end] {
                        if src != target && !existing.contains(&src) {
                            combined.push(src);
                        }
                    }
                    let pruned =
                        self.robust_prune_with_limit(vectors, target, &combined, alpha, max_deg);
                    (target, pruned)
                })
                .collect();
            for (target, pruned) in repruned {
                self.neighbors[target as usize] = pruned;
            }
        }
    }

    fn greedy_search_build(
        &self,
        vectors: &FlatVectors,
        target_node: u32,
        beam_width: usize,
        scratch: &mut BuildScratch,
    ) {
        scratch.reset();
        let query = vectors.get(target_node as usize);

        let start = self.medoid;
        scratch.visit(start);
        let start_dist = if start == target_node {
            0.0
        } else {
            l2_squared(vectors.get(start as usize), query)
        };
        scratch.candidates.push(Candidate {
            id: start,
            distance: start_dist,
        });
        scratch.best.push(MaxCandidate {
            id: start,
            distance: start_dist,
        });

        while let Some(current) = scratch.candidates.pop() {
            if scratch.best.len() >= beam_width
                && scratch
                    .best
                    .peek()
                    .is_some_and(|worst| current.distance > worst.distance)
            {
                break;
            }
            if current.id != target_node {
                scratch.prune_cands.push((current.id, current.distance));
            }

            scratch.unvisited.clear();
            for &neighbor in &self.neighbors[current.id as usize] {
                if scratch.visit(neighbor) {
                    scratch.unvisited.push(neighbor);
                }
            }

            let unvisited_len = scratch.unvisited.len();
            for idx in 0..unvisited_len {
                if idx + 3 < unvisited_len {
                    prefetch_vector(vectors.get(scratch.unvisited[idx + 3] as usize));
                }
                let neighbor = scratch.unvisited[idx];
                let dist = if neighbor == target_node {
                    0.0
                } else {
                    l2_squared(vectors.get(neighbor as usize), query)
                };

                let dominated = scratch.best.len() >= beam_width
                    && scratch.best.peek().is_some_and(|w| dist >= w.distance);
                if !dominated {
                    scratch.candidates.push(Candidate {
                        id: neighbor,
                        distance: dist,
                    });
                    scratch.best.push(MaxCandidate {
                        id: neighbor,
                        distance: dist,
                    });
                    if scratch.best.len() > beam_width {
                        scratch.best.pop();
                    }
                }
            }
        }
    }

    /// Greedy beam search with reusable VisitedSet (zero-alloc per query)
    pub fn greedy_search_fast(
        &self,
        vectors: &FlatVectors,
        query: &[f32],
        beam_width: usize,
        visited: &mut VisitedSet,
    ) -> (Vec<u32>, usize) {
        visited.prepare(vectors.len());

        let mut candidates = BinaryHeap::<Candidate>::with_capacity(beam_width * 2);
        let mut best = BinaryHeap::<MaxCandidate>::with_capacity(beam_width + 1);

        let start = self.medoid;
        let start_dist = l2_squared(vectors.get(start as usize), query);
        candidates.push(Candidate {
            id: start,
            distance: start_dist,
        });
        best.push(MaxCandidate {
            id: start,
            distance: start_dist,
        });
        visited.insert(start);

        let mut visit_count = 1usize;

        while let Some(current) = candidates.pop() {
            if best.len() >= beam_width
                && best
                    .peek()
                    .is_some_and(|worst| current.distance > worst.distance)
            {
                break;
            }

            let nbrs = &self.neighbors[current.id as usize];
            for (idx, &neighbor) in nbrs.iter().enumerate() {
                if idx + 2 < nbrs.len() {
                    prefetch_vector(vectors.get(nbrs[idx + 2] as usize));
                }
                if visited.contains(neighbor) {
                    continue;
                }
                visited.insert(neighbor);
                visit_count += 1;

                let dist = l2_squared(vectors.get(neighbor as usize), query);
                let dominated =
                    best.len() >= beam_width && best.peek().is_some_and(|w| dist >= w.distance);

                if !dominated {
                    candidates.push(Candidate {
                        id: neighbor,
                        distance: dist,
                    });
                    best.push(MaxCandidate {
                        id: neighbor,
                        distance: dist,
                    });
                    if best.len() > beam_width {
                        best.pop();
                    }
                }
            }
        }

        let mut result: Vec<(u32, f32)> = best.into_iter().map(|c| (c.id, c.distance)).collect();
        result.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let ids: Vec<u32> = result.into_iter().map(|(id, _)| id).collect();

        (ids, visit_count)
    }

    /// Greedy beam search driven strictly by compressed in-RAM PQ codes (`n * pq_m` bytes),
    /// avoiding full-vector slab / mmap reads during graph traversal.
    pub(crate) fn greedy_search_pq(
        &self,
        pq_codes: &[u8],
        pq_m: usize,
        pq_table: &[f32],
        beam_width: usize,
        visited: &mut VisitedSet,
    ) -> (Vec<u32>, usize) {
        self.greedy_search_codes(
            pq_codes,
            pq_m,
            |codes| pq_asymmetric_distance(codes, pq_table, 256),
            beam_width,
            visited,
        )
    }

    /// Greedy beam search over flat per-vector codes (`n * stride` bytes), scoring each visited
    /// node with `dist(code)`. The closure is monomorphised per caller, so PQ and RaBitQ share
    /// one traversal without dynamic dispatch in the hot loop.
    pub(crate) fn greedy_search_codes<F: Fn(&[u8]) -> f32>(
        &self,
        codes_flat: &[u8],
        stride: usize,
        dist: F,
        beam_width: usize,
        visited: &mut VisitedSet,
    ) -> (Vec<u32>, usize) {
        let n = self.neighbors.len();
        visited.prepare(n);

        let mut candidates = BinaryHeap::<Candidate>::with_capacity(beam_width * 2);
        let mut best = BinaryHeap::<MaxCandidate>::with_capacity(beam_width + 1);

        let start = self.medoid;
        let start_codes = &codes_flat[start as usize * stride..(start as usize + 1) * stride];
        let start_dist = dist(start_codes);
        candidates.push(Candidate {
            id: start,
            distance: start_dist,
        });
        best.push(MaxCandidate {
            id: start,
            distance: start_dist,
        });
        visited.insert(start);

        let mut visit_count = 1usize;

        while let Some(current) = candidates.pop() {
            if best.len() >= beam_width
                && best
                    .peek()
                    .is_some_and(|worst| current.distance > worst.distance)
            {
                break;
            }

            for &neighbor in &self.neighbors[current.id as usize] {
                if visited.contains(neighbor) {
                    continue;
                }
                visited.insert(neighbor);
                visit_count += 1;

                let codes =
                    &codes_flat[neighbor as usize * stride..(neighbor as usize + 1) * stride];
                let d = dist(codes);

                let dominated =
                    best.len() >= beam_width && best.peek().is_some_and(|w| d >= w.distance);
                if !dominated {
                    candidates.push(Candidate {
                        id: neighbor,
                        distance: d,
                    });
                    best.push(MaxCandidate {
                        id: neighbor,
                        distance: d,
                    });
                    if best.len() > beam_width {
                        best.pop();
                    }
                }
            }
        }

        let mut result: Vec<(u32, f32)> = best.into_iter().map(|c| (c.id, c.distance)).collect();
        result.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let ids: Vec<u32> = result.into_iter().map(|(id, _)| id).collect();

        (ids, visit_count)
    }

    /// Public search entry point (allocates its own VisitedSet)
    pub fn greedy_search(
        &self,
        vectors: &FlatVectors,
        query: &[f32],
        beam_width: usize,
    ) -> (Vec<u32>, usize) {
        let mut visited = VisitedSet::new(vectors.len());
        self.greedy_search_fast(vectors, query, beam_width, &mut visited)
    }

    fn robust_prune(
        &self,
        vectors: &FlatVectors,
        node: u32,
        candidates: &[u32],
        alpha: f32,
    ) -> Vec<u32> {
        self.robust_prune_with_limit(vectors, node, candidates, alpha, self.max_degree)
    }

    fn robust_prune_with_limit(
        &self,
        vectors: &FlatVectors,
        node: u32,
        candidates: &[u32],
        alpha: f32,
        limit: usize,
    ) -> Vec<u32> {
        if candidates.is_empty() || limit == 0 {
            return Vec::new();
        }

        let node_vec = vectors.get(node as usize);
        let mut scored: Vec<(u32, f32)> = candidates
            .iter()
            .filter(|&&c| c != node)
            .map(|&c| (c, l2_squared(vectors.get(c as usize), node_vec)))
            .collect();
        Self::robust_prune_scored(vectors, node, &mut scored, alpha, limit)
    }

    fn robust_prune_scored(
        vectors: &FlatVectors,
        node: u32,
        scored: &mut [(u32, f32)],
        alpha: f32,
        limit: usize,
    ) -> Vec<u32> {
        if scored.is_empty() || limit == 0 {
            return Vec::new();
        }

        scored.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        // Deduplicate in-place and strip self-loops while preserving distance order.
        let mut unique_len = 0usize;
        let mut prev_id = u32::MAX;
        for i in 0..scored.len() {
            let (cid, cdist) = scored[i];
            if cid == node || cid == prev_id {
                continue;
            }
            prev_id = cid;
            scored[unique_len] = (cid, cdist);
            unique_len += 1;
        }
        let pool = &scored[..unique_len];
        if pool.is_empty() {
            return Vec::new();
        }

        // DiskANN two-sweep `occlude_list` schedule (`cur_alpha = 1.0`, then `* 1.2` up to
        // `alpha`): the `1.0` pass preserves long-range inter-cluster highway edges across
        // uncovered directions before the `alpha` pass fills remaining slots with local edges.
        let mut occlude_factor = vec![0.0f32; pool.len()];
        let mut result = Vec::with_capacity(limit.min(pool.len()));
        let mut cur_alpha = 1.0f32;

        while cur_alpha <= alpha + 1e-5 && result.len() < limit {
            for i in 0..pool.len() {
                if result.len() >= limit {
                    break;
                }
                if occlude_factor[i] >= cur_alpha {
                    continue;
                }
                occlude_factor[i] = f32::INFINITY;
                let cand_id = pool[i].0;
                result.push(cand_id);
                let cand_vec = vectors.get(cand_id as usize);

                for j in (i + 1)..pool.len() {
                    if occlude_factor[j] >= alpha {
                        continue;
                    }
                    let djk = l2_squared(cand_vec, vectors.get(pool[j].0 as usize));
                    if djk <= 0.0 {
                        occlude_factor[j] = f32::INFINITY;
                    } else {
                        let ratio = pool[j].1 / djk;
                        if ratio > occlude_factor[j] {
                            occlude_factor[j] = ratio;
                        }
                    }
                }
            }
            if alpha <= 1.0 {
                break;
            }
            cur_alpha *= 1.2;
        }
        result
    }

    /// Remove a deleted node and locally repair each of its live in-neighbors.
    pub(crate) fn repair_deleted(
        &mut self,
        vectors: &FlatVectors,
        deleted: u32,
        tombstones: &[u64],
    ) {
        let deleted_idx = deleted as usize;
        if deleted_idx >= self.neighbors.len() || !is_tombstoned(tombstones, deleted_idx) {
            return;
        }

        let deleted_out: Vec<u32> = self.neighbors[deleted_idx]
            .iter()
            .copied()
            .filter(|&candidate| {
                candidate != deleted && !is_tombstoned(tombstones, candidate as usize)
            })
            .collect();

        if self.medoid == deleted {
            if let Some(replacement) = deleted_out.first().copied().or_else(|| {
                (0..self.neighbors.len())
                    .find(|&node| !is_tombstoned(tombstones, node))
                    .map(|idx| idx as u32)
            }) {
                self.medoid = replacement;
            }
        }

        for source in 0..self.neighbors.len() {
            if source == deleted_idx || !self.neighbors[source].contains(&deleted) {
                continue;
            }

            if is_tombstoned(tombstones, source) {
                self.neighbors[source].retain(|&neighbor| neighbor != deleted);
                continue;
            }

            let mut candidates: Vec<u32> = self.neighbors[source]
                .iter()
                .copied()
                .chain(deleted_out.iter().copied())
                .filter(|&candidate| {
                    candidate != deleted && !is_tombstoned(tombstones, candidate as usize)
                })
                .collect();
            candidates.sort_unstable();
            candidates.dedup();
            self.neighbors[source] =
                self.robust_prune(vectors, source as u32, &candidates, self.alpha);
        }

        self.neighbors[deleted_idx].clear();
    }

    /// Single-pass parallel medoid finding using Rayon row chunks.
    fn find_medoid_parallel(&self, vectors: &FlatVectors) -> u32 {
        let n = vectors.len();
        let dim = vectors.dim;
        if n == 0 || dim == 0 {
            return 0;
        }

        let chunk = 4096usize;
        let num_chunks = n.div_ceil(chunk);
        let sum: Vec<f64> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let lo = c * chunk;
                let hi = ((c + 1) * chunk).min(n);
                let mut acc = vec![0.0f64; dim];
                for i in lo..hi {
                    let row = vectors.get(i);
                    for (dst, &val) in acc.iter_mut().zip(row) {
                        *dst += f64::from(val);
                    }
                }
                acc
            })
            .reduce(
                || vec![0.0f64; dim],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );

        let inv_n = 1.0 / n as f64;
        let centroid: Vec<f32> = sum.into_iter().map(|s| (s * inv_n) as f32).collect();

        (0..n as u32)
            .into_par_iter()
            .map(|i| (i, l2_squared(vectors.get(i as usize), &centroid)))
            .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
            .map_or(0, |(id, _)| id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_flat(n: usize, dim: usize) -> FlatVectors {
        use rand::prelude::*;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x5A11_A4A);
        let mut fv = FlatVectors::with_capacity(dim, n);
        for _ in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| rng.gen()).collect();
            fv.push(&v);
        }
        fv
    }

    #[test]
    fn test_vamana_build_and_search() {
        let vectors = random_flat(200, 32);
        let mut graph = VamanaGraph::new(200, 32, 64, 1.2);
        graph.build(&vectors).unwrap();

        let (results, _) = graph.greedy_search(&vectors, vectors.get(42), 10);
        assert!(!results.is_empty());
        assert!(results.contains(&42));
    }

    #[test]
    fn test_vamana_bounded_degree() {
        let vectors = random_flat(100, 16);
        let mut graph = VamanaGraph::new(100, 8, 32, 1.2);
        graph.build(&vectors).unwrap();

        for neighbors in &graph.neighbors {
            assert!(neighbors.len() <= 8);
        }
    }

    #[test]
    fn test_vamana_seeded_determinism() {
        use rand::SeedableRng;
        let vectors = random_flat(250, 16);
        let mut g1 = VamanaGraph::new(250, 16, 32, 1.2);
        let mut g2 = VamanaGraph::new(250, 16, 32, 1.2);
        g1.build_with_rng(&vectors, &mut rand::rngs::StdRng::seed_from_u64(99))
            .unwrap();
        g2.build_with_rng(&vectors, &mut rand::rngs::StdRng::seed_from_u64(99))
            .unwrap();
        assert_eq!(g1.medoid, g2.medoid);
        assert_eq!(g1.neighbors, g2.neighbors);
    }
}
