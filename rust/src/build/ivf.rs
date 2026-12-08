use super::{kmeans, Rng};
use crate::Vector;

pub fn build(vectors: &[Vector]) -> (Vec<Vector>, Vec<Vec<usize>>) {
    let centers = kmeans::train(vectors, 32, 6, &mut Rng::new(17));
    let mut lists = vec![vec![]; centers.len()];
    for (id, vector) in vectors.iter().enumerate() {
        lists[kmeans::nearest(vector, &centers)].push(id);
    }
    (centers, lists)
}
