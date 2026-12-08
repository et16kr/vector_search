use super::{flat::knn, top_k};
use crate::{residual, squared_l2, Hit, Index, Quantized, Vector};

pub fn ivf(index: &Index, codes: &Quantized, query: &Vector, k: usize, nprobe: usize) -> Vec<Hit> {
    let mut hits = Vec::new();
    for center in knn(&index.centers, query, nprobe) {
        let local = residual(query, &index.centers[center.id]);
        // 선택된 목록의 쿼리 잔차로 거리표 한 개를 만들고 목록 전체에서 재사용한다.
        let mut table = [[0.0; 16]; 4];
        for (block, row) in table.iter_mut().enumerate() {
            let part = [local[2 * block], local[2 * block + 1]];
            for (distance, word) in row.iter_mut().zip(&codes.books[block]) {
                *distance = squared_l2(&part, word);
            }
        }
        for &id in &index.lists[center.id] {
            let packed = codes.packed[id];
            let mut distance = 0.0;
            for (block, row) in table.iter().enumerate() {
                let word = (packed >> (4 * block)) & 15;
                distance += row[word as usize];
            }
            hits.push(Hit { distance, id });
        }
    }
    top_k(hits, k)
}
