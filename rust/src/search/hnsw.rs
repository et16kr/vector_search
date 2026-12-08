use crate::{Graph, Hit};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

// pending은 가까운 순서로 확장하고 best는 가장 먼 후보부터 버린다.
pub fn search_layer(
    graph: &Graph,
    score: &impl Fn(usize) -> f64,
    starts: &[Hit],
    layer: usize,
    ef: usize,
) -> Vec<Hit> {
    let mut pending = BinaryHeap::new();
    let mut best = BinaryHeap::new();
    let mut visited = vec![false; graph.links.len()];
    for &hit in starts {
        pending.push(Reverse(hit));
        best.push(hit);
        visited[hit.id] = true;
    }
    while let Some(Reverse(current)) = pending.pop() {
        if best.len() == ef && current > *best.peek().unwrap() {
            break;
        }
        for &id in &graph.links[current.id][layer] {
            if visited[id] {
                continue;
            }
            visited[id] = true;
            let hit = Hit {
                distance: score(id),
                id,
            };
            if best.len() < ef || hit < *best.peek().unwrap() {
                pending.push(Reverse(hit));
                best.push(hit);
                if best.len() > ef {
                    best.pop();
                }
            }
        }
    }
    best.into_sorted_vec()
}

pub fn descend(graph: &Graph, score: &impl Fn(usize) -> f64, stop: usize) -> Vec<Hit> {
    let Some(entry) = graph.entry else {
        return vec![];
    };
    let mut start = vec![Hit {
        distance: score(entry),
        id: entry,
    }];
    for layer in (stop + 1..graph.links[entry].len()).rev() {
        start = search_layer(graph, score, &start, layer, 1);
    }
    start
}

pub fn search(graph: &Graph, score: impl Fn(usize) -> f64, k: usize, ef: usize) -> Vec<Hit> {
    if graph.entry.is_none() || k == 0 {
        return vec![];
    }
    let start = descend(graph, &score, 0);
    let mut hits = search_layer(graph, &score, &start, 0, ef.max(k));
    hits.truncate(k);
    hits
}
