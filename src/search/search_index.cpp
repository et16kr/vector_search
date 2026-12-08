#include "index.hpp"

#include <algorithm>
#include <functional>
#include <queue>

double squared_l2(const Vector& left, const Vector& right) {
    double sum = 0;
    for (std::size_t d = 0; d < left.size(); ++d) {
        const double diff = left[d] - right[d];
        sum += diff * diff;
    }
    return sum;  // 제곱근을 생략해도 거리 순서는 같다.
}

void keep_nearest(Hits& hits, std::size_t k) {
    std::sort(hits.begin(), hits.end());  // 거리가 같으면 ID가 작은 순서
    if (hits.size() > k) {
        hits.resize(k);
    }
}

// 1. 완전탐색 k-NN: 모든 벡터까지의 거리를 계산한 뒤 앞의 k개를 반환한다.
Hits search_knn(const Vectors& vectors, const Vector& query, std::size_t k) {
    Hits hits;
    for (int id = 0; id < static_cast<int>(vectors.size()); ++id) {
        hits.emplace_back(squared_l2(query, vectors[id]), id);
    }
    keep_nearest(hits, k);
    return hits;
}

// 2. IVF-Flat: 가까운 중심 nprobe개를 고른 뒤, 그 목록에 든 벡터만 검사한다.
Hits search_ivf(const Index& index, const Vector& query, std::size_t k, std::size_t nprobe) {
    const Hits nearest_centers = search_knn(index.centers, query, nprobe);
    Hits hits;
    for (const Hit& center : nearest_centers) {
        for (int id : index.lists[center.second]) {
            hits.emplace_back(squared_l2(query, index.vectors[id]), id);
        }
    }
    keep_nearest(hits, k);
    return hits;
}

// 3. HNSW: 상위 층에서 시작점을 찾고, 0층에서 여러 후보를 유지하며 이웃을 따라간다.
Hits search_hnsw(const Index& index, const Vector& query, std::size_t k, std::size_t ef) {
    const auto score = [&](int id) { return squared_l2(query, index.vectors[id]); };
    return hnsw::search(index, score, k, ef);
}

namespace hnsw {
Hits search(const Index& index, const Score& score, std::size_t k, std::size_t ef) {
    if (index.entry < 0 || k == 0) {
        return {};
    }
    const Hits start = descend(index, score, 0);
    Hits hits = search_layer(index, score, start, 0, std::max(ef, k));
    if (hits.size() > k) {
        hits.resize(k);
    }
    return hits;
}

Hits descend(const Index& index, const Score& score, int stop_level) {
    Hits start{{score(index.entry), index.entry}};
    const int top_level = static_cast<int>(index.graph[index.entry].size()) - 1;
    for (int layer = top_level; layer > stop_level; --layer) {
        // ef=1: 더 가까운 이웃으로 이동하고, 도착한 노드에서 다음 층을 시작한다.
        start = search_layer(index, score, start, layer, 1);
    }
    return start;
}

Hits search_layer(const Index& index, const Score& score, const Hits& starts,
                  int layer, std::size_t ef) {
    std::priority_queue<Hit, Hits, std::greater<Hit>> pending;  // 다음에 확장할 가장 가까운 후보
    std::priority_queue<Hit> best;  // 지금까지 보관한 ef개 중 가장 먼 후보
    std::vector<bool> visited(index.graph.size(), false);
    for (const Hit& start : starts) {
        pending.push(start);
        best.push(start);
        visited[start.second] = true;
    }

    while (!pending.empty()) {
        const Hit current = pending.top();
        pending.pop();
        if (best.size() == ef && current > best.top()) {
            break;  // 남은 확장 후보가 현재 결과 중 가장 먼 후보보다도 멀다.
        }
        for (int id : index.graph[current.second][layer]) {
            if (visited[id]) {
                continue;
            }
            visited[id] = true;
            const Hit hit{score(id), id};
            if (best.size() < ef || hit < best.top()) {
                pending.push(hit);
                best.push(hit);
                if (best.size() > ef) {
                    best.pop();
                }
            }
        }
    }

    Hits nearest;
    while (!best.empty()) {
        nearest.push_back(best.top());
        best.pop();
    }
    std::reverse(nearest.begin(), nearest.end());
    return nearest;
}
}  // namespace hnsw
