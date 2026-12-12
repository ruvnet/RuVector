use super::*;
fn oracle(order: &[u32], edges: &[u32]) -> (u32, u64) {
    let mut peak = 0;
    let mut area = 0;
    for i in 1..=order.len() {
        let l = &order[..i];
        let r = &order[i..];
        let count = l
            .iter()
            .filter(|&&v| {
                edges
                    .chunks_exact(2)
                    .any(|p| p[0] == v && r.contains(&p[1]) || p[1] == v && r.contains(&p[0]))
            })
            .count() as u32;
        peak = peak.max(count);
        area += count as u64;
    }
    (peak, area)
}
#[test]
fn exhaustive() {
    for n in 0..=6u32 {
        let pairs: Vec<_> = (0..n).flat_map(|v| (0..v).map(move |w| [w, v])).collect();
        let natural: Vec<_> = (0..n).collect();
        for mask in 0..1u64 << pairs.len() {
            let edges: Vec<_> = pairs
                .iter()
                .enumerate()
                .filter(|(i, _)| mask >> i & 1 != 0)
                .flat_map(|(_, p)| *p)
                .collect();
            let p = plan(n as usize, &edges).unwrap();
            let mut ids = p.order.clone();
            ids.sort_unstable();
            assert_eq!(ids, natural);
            let score = oracle(&p.order, &edges);
            assert_eq!((p.peak, p.area), score);
            assert!(score <= oracle(&natural, &edges));
        }
    }
}
#[test]
fn mixed() {
    let a = [1, 2, 4, 8, 3, 12];
    // Triangular invertible transform on the source coordinates.
    let b = a.map(|x| x ^ (x << 1));
    let e = infer(1, &a, &[]).unwrap();
    assert_eq!(e, infer(1, &b, &[]).unwrap());
    assert_eq!(e, [1, 0, 4, 0, 4, 1, 3, 2, 5, 2, 5, 3]);
    assert_eq!(plan(6, &e).unwrap().peak, 2);
    let mut multi = vec![0; 66];
    multi[0] = 1;
    multi[63] = 4;
    multi[64] = 1;
    multi[65] = 4;
    assert_eq!(infer(2, &multi, &[]).unwrap(), [31, 0, 32, 0, 32, 31]);
}
#[test]
fn rejected() {
    for e in [&[1][..], &[0, 2]] {
        assert!(plan(2, e).is_err());
    }
    assert!(plan(VERTICES + 1, &[]).is_err());
    assert!(infer(0, &[], &[]).is_err());
    assert!(infer(2, &[1], &[]).is_err());
    assert_eq!(plan(2, &[0, 0, 0, 1, 1, 0]).unwrap().peak, 1);
}
