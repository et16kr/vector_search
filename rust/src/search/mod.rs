pub mod flat;
pub mod hnsw;
pub mod pq;
pub mod rabitq;

use crate::Hit;

fn top_k(mut hits: Vec<Hit>, k: usize) -> Vec<Hit> {
    hits.sort_unstable();
    hits.truncate(k);
    hits
}
