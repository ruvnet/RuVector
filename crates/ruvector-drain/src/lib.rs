//! Online log template mining with Drain.
//!
//! Drain (He, Zhu, Zheng and Lyu, "Drain: An Online Log Parsing Approach
//! with Fixed Depth Tree", ICWS 2017) groups log lines into templates as they
//! arrive. A fixed-depth parse tree routes each line by its token count and
//! its first few tokens to a small set of candidate clusters; the line joins
//! the most similar one if enough of its tokens match, replacing the tokens
//! that differ with a wildcard, or starts a new cluster. Each line costs a
//! bounded tree walk and a scan of one leaf, not of every template.
//!
//! This implementation follows the behaviour of the widely used Drain3
//! (`depth`, `sim_th`, `max_children`, `max_clusters`, `parametrize_numeric_tokens`
//! have the same meaning) without its regex masking, persistence or
//! configuration files.
//!
//! ```
//! use ruvector_drain::{Change, Drain, DrainConfig};
//!
//! let mut drain = Drain::new(DrainConfig::default());
//! let a = drain.add("connection refused to 10.0.3.7:5432");
//! let b = drain.add("connection refused to 10.1.9.2:6379");
//! assert_eq!(a.cluster_id, b.cluster_id);
//! assert_eq!(b.change, Change::TemplateChanged);
//! assert_eq!(drain.template(a.cluster_id).unwrap(), "connection refused to <*>");
//! assert_eq!(drain.match_line("connection refused to db:1"), Some(a.cluster_id));
//! ```
//!
//! `no_std` (needs `alloc`), no dependencies, `forbid(unsafe_code)`, and
//! deterministic: the same lines in the same order give the same clusters
//! and ids.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// The token that stands for a variable field in a template.
pub const WILDCARD: &str = "<*>";

/// Drain parameters. The defaults are Drain3's.
#[derive(Clone, Debug, PartialEq)]
pub struct DrainConfig {
    /// Depth of the parse tree, counting the root and the token-count layer.
    /// As in Drain3, a line is routed by its first `depth - 3` tokens (never
    /// by its last token), so the default 4 routes by the first token.
    /// At least 3.
    pub depth: usize,
    /// Minimum similarity, the fraction of a template's tokens equal to the
    /// line's (wildcards do not count), for the line to join that template.
    /// In `0.0..=1.0`. Lower merges more.
    pub sim_threshold: f64,
    /// Maximum children of an internal tree node. Tokens beyond it are routed
    /// to the node's wildcard child. At least 2.
    pub max_children: usize,
    /// Upper bound on the number of clusters kept. When a new cluster would
    /// exceed it, the least recently matched one is evicted. `None` keeps
    /// every cluster.
    pub max_clusters: Option<usize>,
    /// Characters treated as token separators in addition to whitespace.
    pub extra_delimiters: Vec<char>,
    /// Route tokens that contain a digit to the wildcard branch of the tree,
    /// so that ids and numbers near the start of a line do not split it
    /// from its template.
    pub parametrize_numeric_tokens: bool,
}

impl Default for DrainConfig {
    fn default() -> Self {
        Self {
            depth: 4,
            sim_threshold: 0.4,
            max_children: 100,
            max_clusters: None,
            extra_delimiters: Vec::new(),
            parametrize_numeric_tokens: true,
        }
    }
}

/// Identifier of a cluster. Ids start at 1 and are never reused, even after
/// eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClusterId(pub u32);

/// A template and the number of lines that have joined it.
#[derive(Clone, Debug, PartialEq)]
pub struct LogCluster {
    id: ClusterId,
    tokens: Vec<String>,
    size: u64,
    last_seen: u64,
}

impl LogCluster {
    /// The cluster's id.
    pub fn id(&self) -> ClusterId {
        self.id
    }

    /// The template's tokens, with [`WILDCARD`] for variable fields.
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    /// The template as one string, tokens separated by single spaces.
    pub fn template(&self) -> String {
        self.tokens.join(" ")
    }

    /// Lines that have joined this cluster, including the first.
    pub fn size(&self) -> u64 {
        self.size
    }
}

/// What [`Drain::add`] did to the cluster the line joined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// The line started a new cluster.
    Created,
    /// The line joined a cluster and turned one or more of its tokens into
    /// wildcards.
    TemplateChanged,
    /// The line fitted an existing template as it was.
    Unchanged,
}

/// Result of [`Drain::add`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddResult {
    /// The cluster the line joined or created.
    pub cluster_id: ClusterId,
    /// What happened to that cluster.
    pub change: Change,
    /// The cluster evicted to stay within `max_clusters`, if any.
    pub evicted: Option<ClusterId>,
}

#[derive(Debug, Default)]
struct Node {
    children: BTreeMap<String, usize>,
    clusters: Vec<ClusterId>,
}

/// An online Drain template miner.
#[derive(Debug)]
pub struct Drain {
    config: DrainConfig,
    /// Token count to the index of its first-layer node.
    roots: BTreeMap<usize, usize>,
    nodes: Vec<Node>,
    /// Cluster and the index of the leaf node that holds it.
    clusters: BTreeMap<ClusterId, (LogCluster, usize)>,
    next_id: u32,
    lines: u64,
}

impl Drain {
    /// Create an empty miner.
    ///
    /// # Panics
    ///
    /// If `depth < 3`, `max_children < 2`, `max_clusters == Some(0)`, or
    /// `sim_threshold` is outside `0.0..=1.0`.
    pub fn new(config: DrainConfig) -> Self {
        assert!(config.depth >= 3, "depth must be at least 3");
        assert!(config.max_children >= 2, "max_children must be at least 2");
        assert!(
            (0.0..=1.0).contains(&config.sim_threshold),
            "sim_threshold must be in 0..=1"
        );
        assert!(
            config.max_clusters != Some(0),
            "max_clusters must be positive"
        );
        Self {
            config,
            roots: BTreeMap::new(),
            nodes: Vec::new(),
            clusters: BTreeMap::new(),
            next_id: 1,
            lines: 0,
        }
    }

    /// The configuration.
    pub fn config(&self) -> &DrainConfig {
        &self.config
    }

    /// Split a line into tokens as the miner does.
    pub fn tokenize<'a>(&self, line: &'a str) -> Vec<&'a str> {
        line.split(|c: char| c.is_whitespace() || self.config.extra_delimiters.contains(&c))
            .filter(|t| !t.is_empty())
            .collect()
    }

    /// Add a line: it joins the most similar template in its tree leaf, if
    /// similar enough, or starts a new cluster.
    pub fn add(&mut self, line: &str) -> AddResult {
        self.lines += 1;
        let now = self.lines;
        let tokens = self.tokenize(line);

        if let Some(leaf) = self.search_leaf(&tokens) {
            if let Some(id) = self.best_match(leaf, &tokens, self.config.sim_threshold) {
                let (cluster, _) = self
                    .clusters
                    .get_mut(&id)
                    .expect("leaf lists a live cluster");
                let mut changed = false;
                for (t, l) in cluster.tokens.iter_mut().zip(&tokens) {
                    if t != l && t != WILDCARD {
                        *t = WILDCARD.to_string();
                        changed = true;
                    }
                }
                cluster.size += 1;
                cluster.last_seen = now;
                return AddResult {
                    cluster_id: id,
                    change: if changed {
                        Change::TemplateChanged
                    } else {
                        Change::Unchanged
                    },
                    evicted: None,
                };
            }
        }

        let evicted = match self.config.max_clusters {
            Some(max) if self.clusters.len() >= max => self.evict_least_recent(),
            _ => None,
        };
        let id = ClusterId(self.next_id);
        self.next_id += 1;
        let leaf = self.insert_leaf(&tokens);
        self.nodes[leaf].clusters.push(id);
        let cluster = LogCluster {
            id,
            tokens: tokens.iter().map(|t| t.to_string()).collect(),
            size: 1,
            last_seen: now,
        };
        self.clusters.insert(id, (cluster, leaf));
        AddResult {
            cluster_id: id,
            change: Change::Created,
            evicted,
        }
    }

    /// The cluster whose template the line fits exactly (every non-wildcard
    /// token equal, same token count), without learning from it. Looks in
    /// the line's tree leaf first, then in every cluster with the same token
    /// count, so a line routed differently from its template's first line
    /// still matches.
    pub fn match_line(&self, line: &str) -> Option<ClusterId> {
        let tokens = self.tokenize(line);
        if let Some(id) = self
            .search_leaf(&tokens)
            .and_then(|leaf| self.exact_match(leaf, &tokens))
        {
            return Some(id);
        }
        self.clusters
            .values()
            .map(|(c, _)| c)
            .filter(|c| c.tokens.len() == tokens.len())
            .filter(|c| {
                c.tokens
                    .iter()
                    .zip(&tokens)
                    .all(|(t, l)| t == WILDCARD || t == l)
            })
            // Fewest wildcards (most specific) wins; then the lowest id.
            .min_by_key(|c| (c.tokens.iter().filter(|t| *t == WILDCARD).count(), c.id))
            .map(|c| c.id)
    }

    /// A cluster by id, if it has not been evicted.
    pub fn cluster(&self, id: ClusterId) -> Option<&LogCluster> {
        self.clusters.get(&id).map(|(c, _)| c)
    }

    /// A cluster's template as one string.
    pub fn template(&self, id: ClusterId) -> Option<String> {
        self.cluster(id).map(LogCluster::template)
    }

    /// All clusters, in id order.
    pub fn clusters(&self) -> impl Iterator<Item = &LogCluster> {
        self.clusters.values().map(|(c, _)| c)
    }

    /// Number of clusters.
    pub fn len(&self) -> usize {
        self.clusters.len()
    }

    /// Whether there are no clusters.
    pub fn is_empty(&self) -> bool {
        self.clusters.is_empty()
    }

    /// Lines added so far.
    pub fn lines_seen(&self) -> u64 {
        self.lines
    }

    /// Number of leading tokens used to route a line of `len` tokens.
    fn route_len(&self, len: usize) -> usize {
        (self.config.depth - 2).min(len).saturating_sub(1)
    }

    fn is_param(&self, token: &str) -> bool {
        self.config.parametrize_numeric_tokens && token.bytes().any(|b| b.is_ascii_digit())
    }

    /// Walk the tree without changing it; the leaf the line would be
    /// compared in, if the path exists.
    fn search_leaf(&self, tokens: &[&str]) -> Option<usize> {
        let mut node = *self.roots.get(&tokens.len())?;
        for token in &tokens[..self.route_len(tokens.len())] {
            let children = &self.nodes[node].children;
            node = match children.get(*token).or_else(|| children.get(WILDCARD)) {
                Some(&child) => child,
                None => return None,
            };
        }
        Some(node)
    }

    /// Walk the tree, creating nodes as Drain does; the leaf for a new
    /// cluster with these tokens.
    fn insert_leaf(&mut self, tokens: &[&str]) -> usize {
        let mut node = match self.roots.get(&tokens.len()) {
            Some(&n) => n,
            None => {
                let n = self.new_node();
                self.roots.insert(tokens.len(), n);
                n
            }
        };
        for token in &tokens[..self.route_len(tokens.len())] {
            node = self.child_for(node, token);
        }
        node
    }

    fn child_for(&mut self, node: usize, token: &str) -> usize {
        if let Some(&child) = self.nodes[node].children.get(token) {
            return child;
        }
        let has_wildcard = self.nodes[node].children.contains_key(WILDCARD);
        let n_children = self.nodes[node].children.len();
        let max = self.config.max_children;
        let key = if self.is_param(token) {
            WILDCARD
        } else if has_wildcard {
            if n_children < max {
                token
            } else {
                WILDCARD
            }
        } else if n_children + 1 < max {
            token
        } else {
            // The last free slot is kept for the wildcard child.
            WILDCARD
        };
        if let Some(&child) = self.nodes[node].children.get(key) {
            return child;
        }
        let child = self.new_node();
        self.nodes[node].children.insert(key.to_string(), child);
        child
    }

    fn new_node(&mut self) -> usize {
        self.nodes.push(Node::default());
        self.nodes.len() - 1
    }

    /// The cluster in a leaf that the line should join: the most equal
    /// tokens (wildcards do not count), then the most wildcards, then the
    /// lowest id, if its similarity is at least `sim_threshold`.
    fn best_match(&self, leaf: usize, tokens: &[&str], sim_threshold: f64) -> Option<ClusterId> {
        let mut best: Option<(usize, usize, ClusterId)> = None;
        for (cluster, equal, wildcards) in self.leaf_scores(leaf, tokens) {
            let better = match best {
                None => true,
                Some((e, w, _)) => equal > e || (equal == e && wildcards > w),
            };
            if better {
                best = Some((equal, wildcards, cluster.id));
            }
        }
        let (equal, _, id) = best?;
        let sim = if tokens.is_empty() {
            1.0
        } else {
            equal as f64 / tokens.len() as f64
        };
        (sim >= sim_threshold).then_some(id)
    }

    /// The most specific cluster in a leaf whose template the line fits
    /// exactly: fewest wildcards, then the lowest id.
    fn exact_match(&self, leaf: usize, tokens: &[&str]) -> Option<ClusterId> {
        self.leaf_scores(leaf, tokens)
            .filter(|(_, equal, wildcards)| equal + wildcards == tokens.len())
            .min_by_key(|(c, _, wildcards)| (*wildcards, c.id))
            .map(|(c, _, _)| c.id)
    }

    /// Each same-length cluster in a leaf, with its count of tokens equal to
    /// the line's and its count of wildcards, in id order.
    fn leaf_scores<'s>(
        &'s self,
        leaf: usize,
        tokens: &'s [&'s str],
    ) -> impl Iterator<Item = (&'s LogCluster, usize, usize)> + 's {
        self.nodes[leaf]
            .clusters
            .iter()
            .map(|id| &self.clusters[id].0)
            .filter(move |c| c.tokens.len() == tokens.len())
            .map(move |c| {
                let mut equal = 0;
                let mut wildcards = 0;
                for (t, l) in c.tokens.iter().zip(tokens) {
                    if t == WILDCARD {
                        wildcards += 1;
                    } else if t == l {
                        equal += 1;
                    }
                }
                (c, equal, wildcards)
            })
    }

    fn evict_least_recent(&mut self) -> Option<ClusterId> {
        let id = self
            .clusters
            .values()
            .min_by_key(|(c, _)| (c.last_seen, c.id))
            .map(|(c, _)| c.id)?;
        let (_, leaf) = self.clusters.remove(&id)?;
        self.nodes[leaf].clusters.retain(|c| *c != id);
        Some(id)
    }
}
