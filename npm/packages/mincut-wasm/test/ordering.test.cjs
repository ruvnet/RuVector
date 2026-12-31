const test = require('node:test');
const assert = require('node:assert/strict');

function brute(order, edges) {
  const read = new Set();
  let peak = 0, area = 0;
  for (const node of order) {
    read.add(node);
    const live = new Set();
    for (let i = 0; i < edges.length; i += 2) {
      const a = edges[i], b = edges[i + 1];
      if (read.has(a) !== read.has(b)) live.add(read.has(a) ? a : b);
    }
    peak = Math.max(peak, live.size);
    area += live.size;
  }
  return { peak, area };
}

test('all simple graphs through five vertices, including isolates and disconnected graphs', async () => {
  const { optimizeOrdering } = await import('@ruvector/mincut-wasm/ordering');
  for (let n = 0; n <= 5; ++n) {
    const ids = Array.from({length: n}, (_, i) => i);
    const pairs = ids.flatMap(u => ids.slice(u + 1).map(v => [u, v]));
    for (let mask = 0; mask < (1 << pairs.length); ++mask) {
      const edges = Uint32Array.from(pairs.filter((_, i) => (mask >> i) & 1).flat());
      const saved = edges.slice();
      const plan = optimizeOrdering(n, edges, { strategy: 'compare' });
      assert.deepEqual(edges, saved);
      assert.deepEqual([...plan.order.slice().sort()], ids);
      assert.deepEqual({ peak: plan.peak, area: plan.area }, brute(plan.order, edges));
      assert.ok(plan.peak <= brute(ids, edges).peak);
      assert.ok(plan.planningMs >= plan.partitionMs);
      assert.equal(plan.candidates.length, mask ? 5 : 1);
      for (const c of plan.candidates)
        assert.ok(c.peak > plan.peak || (c.peak === plan.peak && c.area >= plan.area));
    }
  }
});

test('adaptive avoids unnecessary cuts on shuffled paths and large graphs', async () => {
  const { optimizeOrdering } = await import('@ruvector/mincut-wasm/ordering');
  const edges = Uint32Array.of(2, 0, 0, 3, 3, 1);
  const plan = optimizeOrdering(4, edges);
  assert.equal(plan.peak, 1);
  assert.equal(optimizeOrdering(3, Uint32Array.of(0,1,1,2)).candidates.length, 1);
  assert.equal(plan.candidates.length, 3);
  const clique = Uint32Array.from(Array.from({ length: 9 }, (_, i) =>
    Array.from({ length: i }, (_, j) => [i, j]).flat()).flat());
  assert.equal(optimizeOrdering(9, clique).candidates.length, 5);
  assert.equal(optimizeOrdering(129, clique).candidates.length, 3);
  assert.equal(optimizeOrdering(9, clique, { strategy: 'cheap' }).candidates.length, 3);
});

test('reject malformed inputs before invoking WASM', async () => {
  const { optimizeOrdering } = await import('@ruvector/mincut-wasm/ordering');
  for (const n of [-1, 1.2, 2 ** 26]) assert.throws(() => optimizeOrdering(n, new Uint32Array()));
  for (const a of [[0], [0, 2], [0, 0], [1, 0, 0, 1]])
    assert.throws(() => optimizeOrdering(2, Uint32Array.from(a)));
  assert.throws(() => optimizeOrdering(1, []));
  assert.throws(() => optimizeOrdering(1, new Uint32Array(), {strategy:'bogus'}));
});
