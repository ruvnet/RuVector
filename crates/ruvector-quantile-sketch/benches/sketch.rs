use criterion::{black_box, criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use ruvector_quantile_sketch::{QuantileSketch, WindowedSketch};

/// Deterministic log-uniform values over 1e-1 .. 1e5 (lag- and latency-like).
fn values(n: usize) -> Vec<f64> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    (0..n)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let u = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64;
            10f64.powf(-1.0 + 6.0 * u)
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    let vs = values(100_000);

    let mut g = c.benchmark_group("insert");
    g.throughput(Throughput::Elements(vs.len() as u64));
    g.bench_function("QuantileSketch<64> 100k values", |b| {
        b.iter(|| {
            let mut s = QuantileSketch::<64>::new();
            for &v in &vs {
                s.insert(v);
            }
            black_box(s)
        })
    });
    g.bench_function("WindowedSketch<60, 64> 100k values", |b| {
        b.iter(|| {
            let mut w = WindowedSketch::<60, 64>::new(1_000);
            for (t, &v) in vs.iter().enumerate() {
                w.insert(t as u64, v);
            }
            black_box(w.late())
        })
    });
    g.bench_function("exact: sort 100k values (baseline)", |b| {
        b.iter_batched(
            || vs.clone(),
            |mut v| {
                v.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
                black_box(v[v.len() * 99 / 100])
            },
            BatchSize::LargeInput,
        )
    });
    g.finish();

    let full_a = {
        let mut s = QuantileSketch::<64>::new();
        vs[..50_000].iter().for_each(|&v| s.insert(v));
        s
    };
    let full_b = {
        let mut s = QuantileSketch::<64>::new();
        vs[50_000..].iter().for_each(|&v| s.insert(v));
        s
    };
    assert!(full_a.is_collapsed() && full_a.len() == 64);
    c.bench_function("merge two full QuantileSketch<64>", |b| {
        b.iter(|| {
            black_box(QuantileSketch::merged(
                black_box(&full_a),
                black_box(&full_b),
            ))
        })
    });
    c.bench_function("quantile p99 on full QuantileSketch<64>", |b| {
        b.iter(|| black_box(black_box(&full_a).quantile(0.99)))
    });
    let mut w = WindowedSketch::<60, 64>::new(1_000);
    for (t, &v) in vs.iter().enumerate() {
        w.insert(t as u64 * 6 / 10, v);
    }
    c.bench_function("WindowedSketch<60, 64> summary of 60 windows", |b| {
        b.iter(|| black_box(black_box(&w).summary(60)))
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
