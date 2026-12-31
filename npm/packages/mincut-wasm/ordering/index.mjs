import { WasmMinCut } from '@ruvector/mincut-wasm';

// CSR adjacency. The per-row stamp detects repeated undirected edges without
// strings, pair hashes or sorting. Retain the caller's neighbor tie order.
function adjacency(n, edges) {
  if (!Number.isSafeInteger(n) || n < 0 || n > 0x3ffffff)
    throw new RangeError('Expected 0 <= vertexCount < 2^26');
  if (!(edges instanceof Uint32Array) || edges.length % 2 || edges.length > 0xfffffffe)
    throw new TypeError('Expected an even Uint32Array of endpoint IDs');
  const offsets = new Uint32Array(n + 1);
  for (let i = 0; i < edges.length; i += 2) {
    const u = edges[i], v = edges[i + 1];
    if (u >= n || v >= n || u === v) throw new RangeError('Invalid edge endpoints');
    offsets[u + 1]++;
    offsets[v + 1]++;
  }
  for (let i = 1; i <= n; ++i) offsets[i] += offsets[i - 1];
  const neighbors = new Uint32Array(edges.length);
  const cursor = offsets.slice(0, n);
  for (let i = 0; i < edges.length; i += 2) {
    const u = edges[i], v = edges[i + 1];
    neighbors[cursor[u]++] = v;
    neighbors[cursor[v]++] = u;
  }
  cursor.fill(0);
  let seed = 0, degree = Infinity;
  for (let v = 0; v < n; ++v) {
    const size = offsets[v + 1] - offsets[v];
    if (size && size < degree) { seed = v; degree = size; }
    for (let j = offsets[v]; j < offsets[v + 1]; ++j) {
      const u = neighbors[j];
      if (cursor[u] === v + 1) throw new RangeError('Duplicate edge');
      cursor[u] = v + 1;
    }
  }
  return { offsets, neighbors, seed };
}

function breadthFirst(n, { offsets, neighbors, seed }) {
  const seen = new Uint8Array(n), order = new Uint32Array(n);
  let head = 0, tail = 0;
  for (let i = -1; i < n; ++i) {
    const root = i === -1 ? seed : i;
    if (seen[root]) continue;
    order[tail++] = root;
    seen[root] = 1;
    while (head < tail) {
      const v = order[head++];
      for (let j = offsets[v]; j < offsets[v + 1]; ++j) {
        const u = neighbors[j];
        if (seen[u]) continue;
        seen[u] = 1;
        order[tail++] = u;
      }
    }
  }
  return order;
}

// Each vertex is live from its position until its last later neighbor.
// Count interval ends instead of rebuilding a set for each prefix.
function score(order, { offsets, neighbors }, position, ends) {
  ends.fill(0);
  for (let i = 0; i < order.length; ++i) position[order[i]] = i;
  let active = 0, peak = 0, area = 0;
  for (let i = 0; i < order.length; ++i) {
    const v = order[i];
    let last = i;
    for (let j = offsets[v]; j < offsets[v + 1]; ++j)
      last = Math.max(last, position[neighbors[j]]);
    active -= ends[i];
    if (last > i) { ends[last]++; active++; }
    peak = Math.max(peak, active);
    area += active;
  }
  return { peak, area };
}

// Isolated vertices are invisible to the edge-only WASM API. Append them.
function cutOrder(order, edges, offsets) {
  const graph = new WasmMinCut();
  try {
    const cut = graph.batchInsertTyped(edges, new Float64Array(edges.length / 2).fill(1));
    const { s, t } = graph.partition();
    const side = new Uint8Array(order.length);
    if (!s.length || !t.length) throw new Error('Empty partition');
    for (const [label, vertices] of [[1, s], [2, t]]) {
      for (const v of vertices) {
        if (!Number.isInteger(v) || v < 0 || v >= side.length || side[v] ||
            offsets[v] === offsets[v + 1]) throw new Error('Invalid partition');
        side[v] = label;
      }
    }
    let weight = 0;
    for (let i = 0; i < edges.length; i += 2) {
      const a = side[edges[i]], b = side[edges[i + 1]];
      if (!a || !b) throw new Error('Incomplete partition');
      if (a !== b) weight++;
    }
    if (weight !== cut) throw new Error('Partition weight mismatch');
    const result = new Uint32Array(order.length);
    let l = 0, r = s.length, z = r + t.length;
    for (const v of order) result[side[v] === 1 ? l++ : side[v] === 2 ? r++ : z++] = v;
    return result;
  } finally {
    graph.free();
  }
}

export function optimizeOrdering(vertexCount, endpoints, { strategy = 'adaptive' } = {}) {
  const start = performance.now();
  if (!['cheap', 'adaptive', 'compare'].includes(strategy)) throw new RangeError('Unknown strategy');
  const graph = adjacency(vertexCount, endpoints);
  const position = new Uint32Array(vertexCount), ends = new Uint32Array(vertexCount);
  let best;
  const candidates = [];
  function consider(method, order) {
    const { peak, area } = score(order, graph, position, ends);
    candidates.push({ method, peak, area });
    if (!best || peak < best.peak || (peak === best.peak && area < best.area))
      best = { method, peak, area, order };
  }
  const natural = new Uint32Array(vertexCount);
  for (let i = 0; i < vertexCount; ++i) natural[i] = i;
  consider('input', natural);
  let partitionMs = 0;
  // A vertex must survive at least as many steps as it has later
  // neighbors, so every simple graph has area >= edge count.
  const optimal = best.peak === 1 && best.area === endpoints.length / 2;
  if (endpoints.length && (strategy === 'compare' || !optimal)) {
    const bfs = breadthFirst(vertexCount, graph);
    consider('bfs', bfs);
    consider('reverse-bfs', bfs.slice().reverse());
    if (strategy === 'compare' || (strategy === 'adaptive' && vertexCount <= 128 && best.peak >= 8)) {
      const before = performance.now();
      const cut = cutOrder(bfs, endpoints, graph.offsets);
      partitionMs = performance.now() - before;
      consider('cut', cut);
      consider('reverse-cut', cut.slice().reverse());
    }
  }
  return { ...best, candidates, partitionMs, planningMs: performance.now() - start };
}
