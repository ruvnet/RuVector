# ruvector-drain

Online log template mining with Drain's fixed-depth parse tree. No
dependencies, `no_std` (needs `alloc`), `forbid(unsafe_code)`, deterministic.

```rust
use ruvector_drain::{Change, Drain, DrainConfig};

let mut drain = Drain::new(DrainConfig::default());
let a = drain.add("connection refused to 10.0.3.7:5432");
let b = drain.add("connection refused to 10.1.9.2:6379");
assert_eq!(a.cluster_id, b.cluster_id);
assert_eq!(b.change, Change::TemplateChanged);
assert_eq!(drain.template(a.cluster_id).unwrap(), "connection refused to <*>");

// Classify without learning:
assert_eq!(drain.match_line("connection refused to db:1"), Some(a.cluster_id));
```

## What it does

Drain (He, Zhu, Zheng and Lyu, ICWS 2017) groups log lines into templates as
they arrive. A line is routed by its token count and its first few tokens to
one leaf of a fixed-depth tree. There it joins the most similar template,
the one with the largest share of tokens equal to its own, if that share is
at least `sim_threshold`. Tokens that differ become `<*>`. If no template is
similar enough, the line starts a new cluster. Each line costs a bounded tree
walk and a scan of one leaf.

The parameters mean what they mean in Drain3, so its configurations carry
over:

| `DrainConfig` field | Default | Meaning |
| --- | --- | --- |
| `depth` | 4 | Tree depth; a line is routed by its first `depth - 3` tokens, never by its last |
| `sim_threshold` | 0.4 | Share of equal tokens needed to join a template |
| `max_children` | 100 | Children per tree node; extra tokens go to the `<*>` child |
| `max_clusters` | `None` | Bound on clusters; the least recently matched is evicted |
| `extra_delimiters` | none | Separators besides whitespace |
| `parametrize_numeric_tokens` | `true` | Tokens with digits are routed through `<*>` |

`add` reports whether the line created a cluster, changed a template or fit
one as it was, and which cluster, if any, was evicted to stay within
`max_clusters`. That is the signal for "a new kind of log line appeared". Ids
are never reused. `match_line` finds the most specific template a line fits
exactly, without learning. It falls back to every template with the same token
count, so a line routed differently from a template's first line still
matches.

There is no regex masking, persistence or configuration file. Callers that
want to mask known fields (IP addresses, UUIDs) before mining can do it before
calling `add`.

## Evidence

`examples/template_mining.rs` streams 640 labelled lines, 40 from each of 16
templates (seed 42), through one miner. Two of the templates are the
[plausibility](https://github.com/adrianco/plausibility) telemetry
simulator's, and several pairs are near-misses that share most words. It is
the same data set as `ruvector-core`'s `template_clustering` example.

```bash
cargo run --release -p ruvector-drain --example template_mining
```

| depth | sim_threshold | clusters (true 16) | pair precision | pair recall | pair F1 | grouping accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 4 (default) | 0.4 (default) | 15 | 0.886 | 1.000 | 0.940 | 0.875 |
| 4 | 0.6 | 56 | 0.874 | 0.891 | 0.883 | 0.750 |
| 5 | 0.3 to 0.5 | 16 | 1.000 | 1.000 | 1.000 | 1.000 |

At the defaults the one error is a merge of the two near-miss alert templates
`ALERT disk usage on ...` and `ALERT cpu usage on ...` into
`ALERT <*> usage on <*> at <*> exceeds threshold <*>`. Depth 5 routes by the
first two tokens, which keeps them apart. Throughput at the defaults is about
3 million lines per second on one core (Apple M5 Pro, 64 000 lines).
