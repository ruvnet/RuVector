// Run in the package checkout: node bench/ordering.mjs > report.json
import { strict as assert } from 'node:assert';
import { cpus } from 'node:os';

const now = () => performance.now();
const load = now();
const { optimizeOrdering } = await import('@ruvector/mincut-wasm/ordering');
const importMs = now() - load;

const fixtures = [];
for (const name of ['ordered-path', 'interleaved-path', 'ladder']) {
  const n = 24;
  const e = [];
  const label = i => i % 2 ? (i >> 1) + n / 2 : i >> 1;
  if (name === 'ladder') {
    for (let i = 0; i < 12; i++) {
      e.push(i, i + 12);
      if (i) e.push(i - 1, i, i + 11, i + 12);
    }
  } else {
    for (let i = 1; i < n; ++i) {
      if (name === 'ordered-path') e.push(i - 1, i);
      else e.push(label(i - 1), label(i));
    }
  }
  fixtures.push({ name, graphs: [{ n, edges: Uint32Array.from(e) }] });
}
let seed = 123;
const graphs = [];
for (let j = 0; j < 32; ++j) {
  const e = [];
  for (let i = 0; i < 14; ++i) for (let k = 0; k < i; ++k) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    if (seed < 0x50000000) e.push(i, k);
  }
  graphs.push({ n: 14, edges: Uint32Array.from(e) });
}
fixtures.push({ name: 'random32', graphs });

// Exact independent-set count. Tiny fixtures fit 30-bit masks and safe integers.
function solve(n, edges, order) {
  const adj = new Uint32Array(n);
  for (let i = 0; i < edges.length; i += 2) {
    adj[edges[i]] |= 1 << edges[i + 1];
    adj[edges[i + 1]] |= 1 << edges[i];
  }
  let unread = (1 << n) - 1, peakStates = 1, peak = 0;
  let states = new Map([[0, 1]]);
  for (const v of order) {
    unread ^= 1 << v;
    let keep = 0, size = 0;
    for (let u = 0; u < n; ++u) if (!(unread & (1 << u)) && (adj[u] & unread)) {
      keep |= 1 << u;
      size++;
    }
    const next = new Map();
    for (const [key, weight] of states) {
      const off = key & keep, on = (key | (1 << v)) & keep;
      next.set(off, (next.get(off) || 0) + weight);
      if (!(adj[v] & key)) next.set(on, (next.get(on) || 0) + weight);
    }
    states = next;
    peakStates = Math.max(peakStates, states.size);
    peak = Math.max(peak, size);
  }
  return { count: states.get(0), peakStates, peak };
}

// Independent oracle via deleting or choosing the first remaining vertex.
function oracle({ n, edges }) {
  const memo = new Map([[0, 1]]);
  function visit(mask) {
    if (memo.has(mask)) return memo.get(mask);
    const low = mask & -mask, rest = mask ^ low;
    let allowed = rest;
    for (let i = 0; i < edges.length; i += 2) {
      const a = 1 << edges[i], b = 1 << edges[i + 1];
      if (a === low) allowed &= ~b;
      if (b === low) allowed &= ~a;
    }
    const result = visit(rest) + visit(allowed);
    memo.set(mask, result);
    return result;
  }
  return visit((1 << n) - 1);
}

function run({ n, edges }, strategy, expected) {
  const start = now();
  const plan = strategy === 'input'
    ? { method: 'input', order: new Uint32Array(n), partitionMs: 0 }
    : optimizeOrdering(n, edges, { strategy });
  if (strategy === 'input') for (let i = 0; i < n; ++i) plan.order[i] = i;
  const ready = now();
  const result = solve(n, edges, plan.order);
  const end = now();
  assert.equal(result.count, expected);
  if (strategy !== 'input') assert.equal(plan.peak, result.peak);
  return { strategy, chosen: plan.method, ...result, partitionMs: plan.partitionMs,
    planMs: ready - start, solveMs: end - ready, totalMs: end - start };
}

const methods = ['input', 'cheap', 'adaptive', 'compare'];
const rows = [], summary = [];
const warmup = 3, repeats = 21;
for (const fixture of fixtures) {
  const expected = fixture.graphs.map(oracle);
  for (let repeat = -warmup; repeat < repeats; ++repeat) {
    for (let k = 0; k < methods.length; ++k) {
      const strategy = methods[(k + repeat + warmup) % methods.length];
      fixture.graphs.forEach((graph, j) => {
        const row = run(graph, strategy, expected[j]);
        if (repeat >= 0) rows.push({ fixture: fixture.name, graph: j, repeat, ...row });
      });
    }
  }
  for (const method of methods) {
    const sample = rows.filter(r => r.fixture === fixture.name && r.strategy === method);
    const median = key => sample.map(r => r[key]).sort((a, b) => a - b)[sample.length >> 1];
    const item = { fixture: fixture.name, method };
    for (const key of ['peak', 'peakStates', 'planMs', 'partitionMs', 'solveMs', 'totalMs'])
      item[key] = median(key);
    summary.push(item);
  }
}
console.log(JSON.stringify({ node: process.version, platform: process.platform, arch: process.arch,
  cpu: cpus()[0]?.model, importMs, seed: 123, warmup, repeats, summary, rows }));
