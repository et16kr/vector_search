use super::Rng;
use crate::squared_l2;

pub fn nearest<const D: usize>(point: &[f64; D], centers: &[[f64; D]]) -> usize {
    let mut best = 0;
    let mut distance = f64::INFINITY;
    for (id, center) in centers.iter().enumerate() {
        let candidate = squared_l2(point, center);
        if candidate < distance {
            best = id;
            distance = candidate;
        }
    }
    best
}

pub fn train<const D: usize>(
    rows: &[[f64; D]],
    k: usize,
    iterations: usize,
    rng: &mut Rng,
) -> Vec<[f64; D]> {
    assert!(k > 0 && k <= rows.len());
    let mut ids: Vec<_> = (0..rows.len()).collect();
    for i in 0..k {
        let j = i + (rng.next_u64() % (ids.len() - i) as u64) as usize;
        ids.swap(i, j);
    }
    let mut centers: Vec<_> = ids[..k].iter().map(|&i| rows[i]).collect();
    for _ in 0..iterations {
        let mut sums = vec![[0.0; D]; k];
        let mut counts = vec![0usize; k];
        for row in rows {
            let c = nearest(row, &centers);
            counts[c] += 1;
            for (sum, x) in sums[c].iter_mut().zip(row) {
                *sum += x;
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                centers[c] = sums[c].map(|sum| sum / counts[c] as f64);
            }
        }
    }
    centers
}
