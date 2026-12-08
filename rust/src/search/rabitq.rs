use super::{flat::knn, hnsw::search, top_k};
use crate::{residual, rotate, squared_l2, Hit, Index, Quantized, RabitqCode, Rotation, Vector};

struct Query {
    rotated: Vector,
    norm_squared: f64,
}

impl Query {
    fn new(q: &Vector, center: &Vector, rotation: &Rotation) -> Self {
        Self {
            rotated: rotate(rotation, &residual(q, center)),
            norm_squared: squared_l2(q, center),
        }
    }

    fn estimate(&self, code: RabitqCode) -> f64 {
        let mut signed_sum = 0.0;
        for (d, &x) in self.rotated.iter().enumerate() {
            signed_sum += if (code.signs >> d) & 1 == 1 { x } else { -x };
        }
        self.norm_squared + code.norm_squared - 2.0 * code.scale * signed_sum
    }
}

pub fn ivf(index: &Index, codes: &Quantized, query: &Vector, k: usize, nprobe: usize) -> Vec<Hit> {
    let mut hits = Vec::new();
    for center in knn(&index.centers, query, nprobe) {
        let q = Query::new(query, &index.centers[center.id], &codes.rotation);
        for &id in &index.lists[center.id] {
            hits.push(Hit {
                distance: q.estimate(codes.ivf[id]),
                id,
            });
        }
    }
    top_k(hits, k)
}

pub fn hnsw(index: &Index, codes: &Quantized, query: &Vector, k: usize, ef: usize) -> Vec<Hit> {
    let q = Query::new(query, &codes.mean, &codes.rotation);
    search(&index.graph, |id| q.estimate(codes.hnsw[id]), k, ef)
}
