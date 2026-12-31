<p align="center"><img src="https://raw.githubusercontent.com/ruvnet/RuVector/main/assets/ruvector/packages/mincut-wasm.svg" alt="@ruvector/mincut-wasm: weighted dynamic minimum cut in WebAssembly. A graph's lightest cut is highlighted and updated as edges change." width="100%"></p>

# @ruvector/mincut-wasm

Weighted dynamic minimum cut for Node.js and browsers: build a graph from typed-array batches, read the lightest cut, and update edge weights without rebuilding.

**Environments.** Node.js 22+ (CommonJS and ESM) and browsers via the `web` entry. Pure WebAssembly: no native build step and no runtime dependencies.

<!-- weaver:seo:install:start -->
## Install

```bash
npm install @ruvector/mincut-wasm
```
<!-- weaver:seo:install:end -->

## Quickstart

```javascript
const { WasmMinCut } = require('@ruvector/mincut-wasm');

// A triangle: edges 0-1 (weight 2), 1-2 (weight 3), 0-2 (weight 4)
const graph = WasmMinCut.fromEdges([[0, 1, 2], [1, 2, 3], [0, 2, 4]]);
try {
  console.log('min cut value:', graph.minCutValue());
  console.log('cut edges:', JSON.stringify(graph.cutEdges()));

  graph.updateEdge(0n, 1n, 10); // dynamic update, no rebuild
  console.log('after update:', graph.minCutValue());
} finally {
  graph.free(); // WASM memory is released explicitly
}
```

Expected output:

```text
min cut value: 5
cut edges: [{"u":0,"v":1,"weight":2},{"u":1,"v":2,"weight":3}]
after update: 7
```

For bulk loads use `batchInsertTyped(new Uint32Array([u0, v0, u1, v1, ...]), new Float64Array([w0, w1, ...]))`; invalid IDs or weights throw and leave the graph unchanged. Browsers import `@ruvector/mincut-wasm/web` and pass the `.wasm` bytes (exported as `@ruvector/mincut-wasm/wasm`) to `init()`.

Next step: pair it with [`@ruvector/graph-wasm`](https://www.npmjs.com/package/@ruvector/graph-wasm) to store the graph you are cutting.

## Optional vertex ordering

An order can change how many processed vertices still have neighbors to visit.
Use this API when each such vertex costs a slot in downstream computation.

```js
import { optimizeOrdering } from '@ruvector/mincut-wasm/ordering';
const edges = Uint32Array.of(2, 0, 0, 3, 3, 1);
const plan = optimizeOrdering(4, edges);
console.log(plan.order, plan.peak, plan.planningMs); // peak 1
```

Pass dense IDs from zero through vertexCount minus one. Supply every undirected
edge once. This API handles simple graphs with unit weights, including isolated
vertices. It rejects loops and duplicates. Vertex count must be below 2^26.
For the web target, initialize the package's web WASM module before ordering.

The score minimizes peak live vertices among the tested orders and breaks
ties by summed live vertices over all prefixes. ID order always competes.
No guarantee of global optimality, lower memory or faster execution follows.

* `{ strategy: 'cheap' }` adds breadth first traversal and its reverse in
  O(vertices + edges) time and space. Stops early on a certified best score.
* `adaptive` (default) also tries a WASM partition if the best peak is at
  least eight and the graph has at most 128 vertices. These are heuristics.
* `compare` forces evaluation of both directions of a stable partition of
  the traversal for every nonempty edge list. The extra WASM work can dominate.
  The planner verifies coverage and reported cut weight before scoring.

The result includes all candidate scores and the selected order. `planningMs`
includes `partitionMs`. Imports and initialization are separate. Run
`node bench/ordering.mjs > report.json` from the package checkout for independent
set counts checked by deletion recursion, with seed 123, three warmups and 21
rotating trials. The report includes raw rows, upper median summaries, module
import time, planning and solver costs. The benchmark uses small synthetic
graphs and a fixed integer mask solver. Its timings exclude graph generation,
oracle validation and process launch.

<!-- weaver:seo:links:start -->
## Works with / Used by

Part of the [ruv.io](https://ruv.io) open-source stack for WASM, vector database, vector search.

- **Works with** (its runtime dependencies): no other ruvnet package (standalone)
- **Used by** (published packages that depend on it): [`agentdb`](https://www.npmjs.com/package/agentdb) (optional), [`agentic-flow`](https://www.npmjs.com/package/agentic-flow) (optional), [`ruvector`](https://www.npmjs.com/package/ruvector) (optional)
<!-- weaver:seo:links:end -->

<!-- weaver:seo:footer:start -->
---

Built by [rUv](https://ruv.io) · [ruv.io](https://ruv.io) · [Source](https://github.com/ruvnet/ruvector)
<!-- weaver:seo:footer:end -->
