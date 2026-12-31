# ruvector-frontier

An experimental standalone Rust library for choosing an order on an undirected graph. A vertex remains live after processing it if a neighbor has yet to be processed. The planner minimizes peak live vertices first, then the sum across cuts, among three candidates. This is a structural proxy for memory. It does not predict latency or the number of feasible assignments. Use it only where variables can be reordered.

## Reproduce on Linux

Tested with Rust 1.91.1, Node 24.24.0 and Linux x64. Run from crates/ruvector-frontier.

```sh
cargo test --locked --release
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --locked --version 0.2.105
export NATIVE=1
sh build.sh
node verify.cjs
node bench.cjs > report.json
```

Omit NATIVE to build and test only WASM. This crate has its own workspace and lockfile. It neither modifies root features nor installs binaries. The node feature uses napi-rs on Linux only. No native compilation is required at install time. The build expects a local linker. Keep the output directory intact. Use a worker for large synchronous calls.

```js
const {planner} = require('./index.cjs');
const plan = planner(); // or planner('native') after building on Linux
const links = Uint32Array.of(0, 2, 2, 1, 1, 3);
console.log(plan(4, links)); // peak 1
// Observation 2 is the XOR of 0 and 1. Each row occupies one word.
console.log(plan(3, new Uint32Array(), Uint32Array.of(1, 2, 3))); // peak 2
```

Rust callers can use plan directly, or call infer before plan. Supply vertex count, flat endpoint pairs with zero based indices, and optionally equal length binary rows in a row major Uint32Array, one row per vertex. Pad the final word of every row with zeros. Duplicates and loops are permitted. Adjacency order can affect tie breaking. Limits are 2^20 vertices and 2^22 edge pairs including inferred relationships. Inference accepts up to 4096 observations of at most 256 words each. Empty rows array disables inference. Use the checked JS wrapper for application calls.

## Algorithm

Use packed Gaussian elimination with an identity tag on each observation. A zero residual yields a dependency on the already independent observations plus the new row. These relations form a basis since each has a distinct latest dependent row. Adding a clique per relation allows a general graph planner to see implied ties. For disjoint independent triples with one relation per triple this recovers the triples under row shuffles and invertible changes of source coordinates. Overlapping relations can yield a dense basis. There is no claim to recover a unique or sparsest presentation. Expansion exceeding the edge limit returns an error.

Use a compressed adjacency array. For each component, take the last vertex of a breadth first sweep and traverse again, preferring lower degree neighbors within each expansion. Compare this order and its reverse to natural order. Each processed vertex contributes a half open interval ending at its last neighbor. Track interval endings and stop scoring when a candidate cannot improve the incumbent. For n vertices and m edge pairs this takes O(n + m + n log n) time and O(n + m) space, excluding inference. Inference needs at most O(n² (w + ceil(n/32))) word operations for w input words per row, plus the edges emitted.

## Checks and measurements

The Rust tests compare scores with a direct definition on every simple graph through six vertices. verify.cjs independently constructs small dependency relations by enumerating subset XORs, checks scores by scanning each cut, and compares the two builds on 3000 cases. bench.cjs uses 256 triangles linked in a chain, then permutes their labels. The mixed variant supplies only chain links and a triangular invertible transformation of the independent source rows. A separate checker uses the explicit graph.

Report the raw binding cost including argument transfer, graph construction, inference when requested, ordering and scoring. Fixture generation, JS wrapper, independent checks, import and downstream consumers are excluded. Module load is reported separately. Samples are 51 batches of five calls after 15 warmups. The two runtimes alternate first position. These synthetic fixtures test order quality and planning overhead only. The input order is free to choose. This crate does not change existing package defaults.
