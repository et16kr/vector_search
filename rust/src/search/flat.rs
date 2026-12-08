use super::top_k;
use crate::{squared_l2, Hit, Index, Vector};

// 전체 벡터 또는 IVF의 중심들을 완전탐색한다.
pub fn knn(rows: &[Vector], query: &Vector, k: usize) -> Vec<Hit> {
    let hits = rows
        .iter()
        .enumerate()
        .map(|(id, row)| Hit {
            distance: squared_l2(row, query),
            id,
        })
        .collect();
    top_k(hits, k)
}

pub fn ivf(index: &Index, query: &Vector, k: usize, nprobe: usize) -> Vec<Hit> {
    let mut hits = Vec::new();
    for center in knn(&index.centers, query, nprobe) {
        for &id in &index.lists[center.id] {
            hits.push(Hit {
                distance: squared_l2(&index.vectors[id], query),
                id,
            });
        }
    }
    top_k(hits, k)
}

pub fn hnsw(index: &Index, query: &Vector, k: usize, ef: usize) -> Vec<Hit> {
    super::hnsw::search(
        &index.graph,
        |id| squared_l2(&index.vectors[id], query),
        k,
        ef,
    )
}
