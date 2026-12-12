//! Minimize the number of previously visited vertices with a future neighbor.
//! The score is exact for each candidate. The choice of order is heuristic.
#![deny(unsafe_code)]

const VERTICES: usize = 1 << 20;
const PAIRS: usize = 1 << 22;

#[derive(Debug, PartialEq, Eq)]
pub struct Plan {
    pub order: Vec<u32>,
    pub peak: u32,
    pub area: u64,
}

struct Graph {
    offsets: Vec<usize>,
    adj: Vec<u32>,
}
impl Graph {
    fn build(n: usize, edges: &[u32]) -> Result<Self, &'static str> {
        if n > VERTICES || edges.len() > PAIRS * 2 || edges.len() % 2 != 0 {
            return Err("invalid size or incomplete edge pair");
        }
        let mut offsets = vec![0usize; n + 1];
        for &v in edges {
            if v as usize >= n {
                return Err("edge endpoint out of range");
            }
            offsets[v as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut cursor = offsets[..n].to_vec();
        let mut adj = vec![0; edges.len()];
        for pair in edges.chunks_exact(2) {
            for (v, w) in [(pair[0], pair[1]), (pair[1], pair[0])] {
                let p = &mut cursor[v as usize];
                adj[*p] = w;
                *p += 1;
            }
        }
        Ok(Self { offsets, adj })
    }
    fn neighbors(&self, v: u32) -> &[u32] {
        let i = v as usize;
        &self.adj[self.offsets[i]..self.offsets[i + 1]]
    }
    // Each visited vertex contributes one half-open interval [here,last).
    // Reuse scratch across candidates and stop as soon as a candidate loses.
    fn score(
        &self,
        order: &[u32],
        pos: &mut [usize],
        ends: &mut [u32],
        limit: (u32, u64),
    ) -> (u32, u64) {
        ends.fill(0);
        for (i, &v) in order.iter().enumerate() {
            pos[v as usize] = i;
        }
        let (mut peak, mut area, mut live) = (0, 0u64, 0);
        for (i, &v) in order.iter().enumerate() {
            live -= ends[i];
            let mut last = i;
            for &w in self.neighbors(v) {
                last = last.max(pos[w as usize]);
            }
            if last > i {
                ends[last] += 1;
                live += 1;
            }
            peak = peak.max(live);
            area += live as u64;
            if (peak, area) >= limit {
                break;
            }
        }
        (peak, area)
    }
}

/// Flat undirected endpoint pairs. Duplicates and loops are allowed.
/// The returned (peak,area) never exceeds the input order's lexicographic score.
pub fn plan(n: usize, edges: &[u32]) -> Result<Plan, &'static str> {
    let g = Graph::build(n, edges)?;
    let mut pos = vec![0; n];
    let mut ends = vec![0; n];
    let mut best: Vec<u32> = (0..n as u32).collect();
    let mut cost = g.score(&best, &mut pos, &mut ends, (u32::MAX, u64::MAX));
    if cost.0 > 0 {
        // Cuthill-McKee style traversal. The output buffer doubles as a queue.
        // Find a peripheral start in each component by a linear sweep.
        // Each vertex moves unseen -> discovered -> emitted exactly once.
        let mut seen = vec![0u8; n];
        let mut sweep = Vec::new();
        let mut queue = Vec::with_capacity(n);
        for root in 0..n as u32 {
            if seen[root as usize] != 0 {
                continue;
            }
            sweep.clear();
            sweep.push(root);
            seen[root as usize] = 1;
            let mut i = 0;
            while i < sweep.len() {
                for &w in g.neighbors(sweep[i]) {
                    if seen[w as usize] == 0 {
                        seen[w as usize] = 1;
                        sweep.push(w);
                    }
                }
                i += 1;
            }
            let first = sweep[i - 1];
            let mut head = queue.len();
            queue.push(first);
            seen[first as usize] = 2;
            while head < queue.len() {
                let start = queue.len();
                for &w in g.neighbors(queue[head]) {
                    if seen[w as usize] == 1 {
                        seen[w as usize] = 2;
                        queue.push(w);
                    }
                }
                queue[start..].sort_unstable_by_key(|&v| (g.neighbors(v).len(), v));
                head += 1;
            }
        }
        for reverse in [false, true] {
            if reverse {
                queue.reverse();
            }
            let score = g.score(&queue, &mut pos, &mut ends, cost);
            if score < cost {
                best.copy_from_slice(&queue);
                cost = score;
            }
        }
    }
    Ok(Plan {
        order: best,
        peak: cost.0,
        area: cost.1,
    })
}

/// Discover a basis of dependencies among binary observations by carrying
/// identity tags through elimination. Each relation becomes a clique.
/// Reject dense expansions before they can exceed the graph budget.
pub fn infer(stride: usize, rows: &[u32], edges: &[u32]) -> Result<Vec<u32>, &'static str> {
    if !(1..=256).contains(&stride)
        || rows.len() % stride != 0
        || rows.len() / stride > 4096
        || edges.len() % 2 != 0
        || edges.len() > 2 * PAIRS
    {
        return Err("bad row dimensions or edge size");
    }
    let n = rows.len() / stride;
    if edges.iter().any(|&v| v as usize >= n) {
        return Err("edge endpoint out of range");
    }
    let mut out = edges.to_vec();
    let words = stride + n.div_ceil(32);
    let mut pivots = vec![None::<Vec<u32>>; stride * 32];
    let mut tmp = vec![0; words];
    let mut ids = Vec::new();
    for (i, row) in rows.chunks_exact(stride).enumerate() {
        tmp[..stride].copy_from_slice(row);
        tmp[stride..].fill(0);
        tmp[stride + i / 32] = 1 << (i % 32);
        let mut k = 0;
        loop {
            while k < stride && tmp[k] == 0 {
                k += 1;
            }
            if k == stride {
                ids.clear();
                for (j, &word) in tmp[stride..].iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        ids.push((32 * j) as u32 + bits.trailing_zeros());
                        bits &= bits - 1;
                    }
                }
                if out.len() + ids.len() * (ids.len() - 1) > 2 * PAIRS {
                    return Err("relation expansion exceeds edge budget");
                }
                for (j, &u) in ids.iter().enumerate() {
                    for &v in &ids[..j] {
                        out.extend([u, v]);
                    }
                }
                break;
            }
            let p = k * 32 + tmp[k].trailing_zeros() as usize;
            if let Some(base) = &pivots[p] {
                for (x, &y) in tmp[k..].iter_mut().zip(&base[k..]) {
                    *x ^= y;
                }
            } else {
                pivots[p] = Some(tmp.clone());
                break;
            }
        }
    }
    Ok(out)
}

#[cfg(any(
    all(feature = "node", target_os = "linux"),
    all(feature = "wasm", target_arch = "wasm32")
))]
fn packed(n: f64, edges: &[u32], rows: &[u32]) -> Result<Vec<u32>, &'static str> {
    if !(0.0..=VERTICES as f64).contains(&n) || n.fract() != 0.0 {
        return Err("invalid vertex count");
    }
    let n = n as usize;
    let discovered;
    let graph = if rows.is_empty() {
        edges
    } else {
        if n == 0 || rows.len() % n != 0 {
            return Err("invalid observation matrix");
        }
        discovered = infer(rows.len() / n, rows, edges)?;
        &discovered
    };
    let p = plan(n, graph)?;
    let mut result = Vec::with_capacity(n + 3);
    result.extend([p.peak, p.area as u32, (p.area >> 32) as u32]);
    result.extend(p.order);
    Ok(result)
}

#[cfg(all(feature = "wasm", target_arch = "wasm32"))]
#[wasm_bindgen::prelude::wasm_bindgen(js_name=planFrontier)]
pub fn wasm_plan(n: f64, edges: &[u32], rows: &[u32]) -> Result<Vec<u32>, String> {
    packed(n, edges, rows).map_err(String::from)
}

#[cfg(all(feature = "node", target_os = "linux"))]
#[napi_derive::napi(js_name = "planFrontier")]
pub fn node_plan(
    n: f64,
    edges: napi::bindgen_prelude::Uint32Array,
    rows: napi::bindgen_prelude::Uint32Array,
) -> napi::Result<napi::bindgen_prelude::Uint32Array> {
    packed(n, &edges, &rows)
        .map(Into::into)
        .map_err(napi::Error::from_reason)
}

#[cfg(test)]
mod tests;
