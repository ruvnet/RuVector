//! In-memory HNSW graph construction for `CREATE INDEX` / `REINDEX`.
//!
//! The on-disk insert path (`hnsw_insert_vector`) pins and locks a buffer for
//! every distance evaluation and every neighbor-list read, which dominates
//! build time. During a bulk build the whole graph is instead constructed here,
//! in plain Rust memory, and written to pages once by `hnsw_bulk`.
//!
//! The graph rules match the on-disk insert path exactly, so an index built
//! here is the same kind of graph `hnsw_insert_vector` produces:
//! - forward links: the `m0` (layer 0) or `m` (upper layers) closest results of
//!   an `ef_construction`-wide beam search;
//! - backward links: appended to each selected neighbor, which keeps its
//!   closest `max_links_l0` / `max_links_upper` entries when over capacity;
//! - the entry point moves to a new node whose level exceeds the current top.
//!
//! Construction can run on several threads (hnswlib-style: one lock per node's
//! neighbor lists, one lock for the entry point). Nothing in this module calls
//! into PostgreSQL, so it is safe to run off the backend's main thread.

use parking_lot::Mutex;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

use crate::distance::{distance, DistanceMetric};

/// Graph construction parameters (mirrors the on-disk insert path).
#[derive(Debug, Clone, Copy)]
pub(crate) struct BuildParams {
    pub m: usize,
    pub m0: usize,
    pub ef_construction: usize,
    pub max_links_l0: usize,
    pub max_links_upper: usize,
    pub metric: DistanceMetric,
}

/// A link to another node: (node id, distance between the two nodes).
pub(crate) type Link = (u32, f32);

/// Collects vectors during the heap scan, then builds the graph.
pub(crate) struct GraphBuilder {
    dims: usize,
    params: BuildParams,
    vectors: Vec<f32>,
    levels: Vec<u8>,
    estimated_bytes: usize,
}

/// A finished graph: `links[node][layer]` holds that node's neighbors.
pub(crate) struct BuiltGraph {
    pub entry: Option<u32>,
    pub max_layer: usize,
    pub levels: Vec<u8>,
    pub links: Vec<Vec<Vec<Link>>>,
    vectors: Vec<f32>,
    dims: usize,
}

/// The build stopped because `should_abort` returned true or a thread panicked.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum BuildError {
    Aborted,
    WorkerPanicked,
}

impl BuildParams {
    fn max_select(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m0
        } else {
            self.m
        }
    }
    fn max_links(&self, layer: usize) -> usize {
        if layer == 0 {
            self.max_links_l0
        } else {
            self.max_links_upper
        }
    }
}

impl GraphBuilder {
    pub fn new(dims: usize, params: BuildParams) -> Self {
        Self {
            dims,
            params,
            vectors: Vec::new(),
            levels: Vec::new(),
            estimated_bytes: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.levels.len()
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Bytes this node will occupy once built: its vector plus full neighbor lists.
    pub fn node_bytes(&self, level: usize) -> usize {
        let link = std::mem::size_of::<Link>();
        let lists = self.params.max_links_l0 * link + level * self.params.max_links_upper * link;
        self.dims * std::mem::size_of::<f32>() + lists + 64 + (level + 1) * 24
    }

    /// Memory the finished graph is expected to need.
    pub fn estimated_bytes(&self) -> usize {
        self.estimated_bytes
    }

    /// Add a vector with a pre-drawn level. Panics if the length is not `dims`.
    pub fn push(&mut self, vector: &[f32], level: usize) {
        assert_eq!(
            vector.len(),
            self.dims,
            "vector length must match index dimensions"
        );
        self.estimated_bytes += self.node_bytes(level);
        self.vectors.extend_from_slice(vector);
        self.levels.push(level as u8);
    }

    /// Build the graph on `threads` threads (the caller counts as one).
    ///
    /// `on_spawned` runs on the calling thread once all helper threads exist
    /// (the PostgreSQL glue restores its signal mask there). `should_abort` is
    /// polled on the calling thread only.
    pub fn build(
        self,
        threads: usize,
        on_spawned: impl FnOnce(),
        mut should_abort: impl FnMut() -> bool,
    ) -> Result<BuiltGraph, BuildError> {
        let n = self.levels.len();
        let shared = Shared {
            dims: self.dims,
            params: self.params,
            vectors: &self.vectors,
            levels: &self.levels,
            links: self
                .levels
                .iter()
                .map(|&l| Mutex::new(vec![Vec::new(); l as usize + 1]))
                .collect(),
            top: Mutex::new(None),
            next: AtomicUsize::new(1),
            abort: AtomicBool::new(false),
        };
        if n > 0 {
            shared.insert(0, &mut Visited::new(n));
        }
        let helpers = threads.max(1).min(n.max(1)) - 1;
        let panicked = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..helpers)
                .map(|_| scope.spawn(|| shared.run(&mut || false)))
                .collect();
            on_spawned();
            // A panic on this thread must not unwind past the helpers.
            let me = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                shared.run(&mut should_abort)
            }));
            if me.is_err() {
                shared.abort.store(true, AtomicOrdering::Relaxed);
            }
            let others = handles
                .into_iter()
                .map(|h| h.join().is_err())
                .fold(false, |a, b| a | b);
            me.is_err() || others
        });
        if panicked {
            return Err(BuildError::WorkerPanicked);
        }
        if shared.abort.load(AtomicOrdering::Relaxed) {
            return Err(BuildError::Aborted);
        }
        let top = *shared.top.lock();
        let links = shared.links.into_iter().map(Mutex::into_inner).collect();
        Ok(BuiltGraph {
            entry: top.map(|(e, _)| e),
            max_layer: top.map(|(_, l)| l).unwrap_or(0),
            levels: self.levels,
            links,
            vectors: self.vectors,
            dims: self.dims,
        })
    }
}

impl BuiltGraph {
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    pub fn vector(&self, id: usize) -> &[f32] {
        &self.vectors[id * self.dims..(id + 1) * self.dims]
    }

    /// Nodes whose layer-0 list is shorter than `min_links`. Every node
    /// inserted once the graph holds `ef_construction` nodes gets at least
    /// `m0` links, so a non-zero count past that point means lost links.
    pub fn short_layer0_nodes(&self, skip_first: usize, min_links: usize) -> usize {
        self.links
            .iter()
            .skip(skip_first)
            .filter(|layers| layers[0].len() < min_links)
            .count()
    }
}

struct Shared<'a> {
    dims: usize,
    params: BuildParams,
    vectors: &'a [f32],
    levels: &'a [u8],
    links: Vec<Mutex<Vec<Vec<Link>>>>,
    /// (entry point, its level). The lock also serialises raising the top.
    top: Mutex<Option<(u32, usize)>>,
    next: AtomicUsize,
    abort: AtomicBool,
}

impl Shared<'_> {
    fn run(&self, should_abort: &mut dyn FnMut() -> bool) {
        let mut visited = Visited::new(self.levels.len());
        // Poll before the first insert, then every 32 inserts.
        let mut since_poll = 31usize;
        loop {
            if self.abort.load(AtomicOrdering::Relaxed) {
                return;
            }
            since_poll += 1;
            if since_poll >= 32 {
                since_poll = 0;
                if should_abort() {
                    self.abort.store(true, AtomicOrdering::Relaxed);
                    return;
                }
            }
            let id = self.next.fetch_add(1, AtomicOrdering::Relaxed);
            if id >= self.levels.len() {
                return;
            }
            self.insert(id as u32, &mut visited);
        }
    }

    fn vector(&self, id: u32) -> &[f32] {
        let start = id as usize * self.dims;
        &self.vectors[start..start + self.dims]
    }

    fn dist(&self, query: &[f32], id: u32) -> f32 {
        distance(query, self.vector(id), self.params.metric)
    }

    fn neighbors(&self, id: u32, layer: usize) -> Vec<Link> {
        self.links[id as usize]
            .lock()
            .get(layer)
            .cloned()
            .unwrap_or_default()
    }

    fn insert(&self, id: u32, visited: &mut Visited) {
        let level = self.levels[id as usize] as usize;
        let query = self.vector(id);

        // Hold the top lock for the whole insert when this node raises the top.
        let mut top_guard = self.top.lock();
        let (entry, top_level) = match *top_guard {
            None => {
                *top_guard = Some((id, level));
                return;
            }
            Some(t) => t,
        };
        let raising = level > top_level;
        let held = if raising {
            Some(top_guard)
        } else {
            drop(top_guard);
            None
        };

        let mut current = entry;
        let mut current_dist = self.dist(query, current);
        for layer in ((level + 1)..=top_level).rev() {
            loop {
                let mut improved = false;
                for (n, _) in self.neighbors(current, layer) {
                    let d = self.dist(query, n);
                    if d < current_dist {
                        current = n;
                        current_dist = d;
                        improved = true;
                    }
                }
                if !improved {
                    break;
                }
            }
        }

        // Search every layer before publishing anything. Back-links make this
        // node reachable to other threads; if that happened layer by layer, a
        // thread could reach it at layer 1 while its layer-0 list was still
        // empty, link only to it, and then lose that link when the list was
        // written.
        let insert_top = level.min(top_level);
        let mut selected_by_layer = vec![Vec::new(); insert_top + 1];
        for layer in (0..=insert_top).rev() {
            let found = self.search_layer(query, current, layer, visited);
            let selected: Vec<Link> = found
                .into_iter()
                .take(self.params.max_select(layer))
                .collect();
            if let Some(&(best, _)) = selected.first() {
                current = best;
            }
            selected_by_layer[layer] = selected;
        }

        {
            let mut own = self.links[id as usize].lock();
            for (layer, selected) in selected_by_layer.iter().enumerate() {
                own[layer] = selected.clone();
            }
        }

        for (layer, selected) in selected_by_layer.iter().enumerate() {
            let cap = self.params.max_links(layer);
            for &(n, d) in selected {
                let mut guard = self.links[n as usize].lock();
                if let Some(list) = guard.get_mut(layer) {
                    list.push((id, d));
                    if list.len() > cap {
                        list.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
                        list.truncate(cap);
                    }
                }
            }
        }

        if let Some(mut guard) = held {
            *guard = Some((id, level));
        }
    }

    /// Beam search of width `ef_construction` on one layer, nearest first.
    fn search_layer(
        &self,
        query: &[f32],
        entry: u32,
        layer: usize,
        visited: &mut Visited,
    ) -> Vec<Link> {
        let ef = self.params.ef_construction.max(1);
        visited.clear();
        let entry_dist = self.dist(query, entry);
        visited.insert(entry);
        let mut candidates = BinaryHeap::new(); // nearest on top
        let mut results = BinaryHeap::new(); // furthest on top
        candidates.push(Near(entry_dist, entry));
        results.push(Far(entry_dist, entry));

        while let Some(Near(cd, c)) = candidates.pop() {
            let worst = results.peek().map(|f: &Far| f.0).unwrap_or(f32::MAX);
            if cd > worst && results.len() >= ef {
                break;
            }
            for (n, _) in self.neighbors(c, layer) {
                if !visited.insert(n) {
                    continue;
                }
                let d = self.dist(query, n);
                let worst = results.peek().map(|f| f.0).unwrap_or(f32::MAX);
                if d < worst || results.len() < ef {
                    candidates.push(Near(d, n));
                    results.push(Far(d, n));
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }
        let mut out: Vec<Link> = results.into_iter().map(|Far(d, n)| (n, d)).collect();
        out.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        out
    }
}

/// Min-heap entry (nearest first).
struct Near(f32, u32);
/// Max-heap entry (furthest first).
struct Far(f32, u32);

impl PartialEq for Near {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl Eq for Near {}
impl PartialOrd for Near {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Near {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.partial_cmp(&self.0).unwrap_or(Ordering::Equal)
    }
}
impl PartialEq for Far {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl Eq for Far {}
impl PartialOrd for Far {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Far {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.partial_cmp(&o.0).unwrap_or(Ordering::Equal)
    }
}

/// Epoch-stamped visited set: O(1) clear between searches.
struct Visited {
    marks: Vec<u32>,
    epoch: u32,
}

impl Visited {
    fn new(n: usize) -> Self {
        Self {
            marks: vec![0; n],
            epoch: 0,
        }
    }
    fn clear(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.marks.iter_mut().for_each(|m| *m = 0);
            self.epoch = 1;
        }
    }
    /// Returns true if `id` was not yet visited.
    fn insert(&mut self, id: u32) -> bool {
        let slot = &mut self.marks[id as usize];
        if *slot == self.epoch {
            return false;
        }
        *slot = self.epoch;
        true
    }
}

#[cfg(test)]
#[path = "hnsw_build_tests.rs"]
mod tests;
