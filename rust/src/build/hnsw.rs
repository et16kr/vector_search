use super::Rng;
use crate::{
    search::hnsw::{descend, search_layer},
    squared_l2, Graph, Hit, Vector,
};

pub fn build(vectors: &[Vector]) -> Graph {
    let m = 6;
    let mut graph = Graph::default();
    let mut rng = Rng::new(23);
    for (id, vector) in vectors.iter().enumerate() {
        let mut level = 0;
        while rng.unit() < 1.0 / m as f64 {
            level += 1;
        }
        graph.links.push(vec![vec![]; level + 1]);
        let Some(entry) = graph.entry else {
            graph.entry = Some(id);
            continue;
        };
        let top = graph.links[entry].len() - 1;
        let score = |other| squared_l2(vector, &vectors[other]);
        let mut starts = descend(&graph, &score, level);
        for layer in (0..=level.min(top)).rev() {
            starts = search_layer(&graph, &score, &starts, layer, 24);
            let limit = if layer == 0 { 2 * m } else { m };
            for hit in starts.iter().take(m) {
                let neighbor = hit.id;
                graph.links[id][layer].push(neighbor);
                let reverse = &mut graph.links[neighbor][layer];
                reverse.push(id);
                if reverse.len() > limit {
                    let farthest = reverse
                        .iter()
                        .enumerate()
                        .max_by_key(|&(_, &other)| Hit {
                            distance: squared_l2(&vectors[neighbor], &vectors[other]),
                            id: other,
                        })
                        .unwrap()
                        .0;
                    reverse.remove(farthest);
                }
            }
        }
        if level > top {
            graph.entry = Some(id);
        }
    }
    graph
}
