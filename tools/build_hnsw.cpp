#include "builders.hpp"

#include <algorithm>
#include <random>

void build_hnsw(Index& index) {
    constexpr std::size_t M = 6;
    constexpr std::size_t ef_construction = 24;
    std::mt19937 rng(23);
    std::bernoulli_distribution promote(1.0 / M);
    int top_level = -1;
    for (int id = 0; id < static_cast<int>(index.vectors.size()); ++id) {
        int level = 0;
        while (promote(rng)) {
            ++level;
        }
        index.graph.emplace_back(level + 1);
        if (index.entry >= 0) {
            const Vector& query = index.vectors[id];
            const hnsw::Score score = [&](int other) { return squared_l2(query, index.vectors[other]); };
            Hits starts = hnsw::descend(index, score, level);
            for (int layer = std::min(level, top_level); layer >= 0; --layer) {
                starts = hnsw::search_layer(index, score, starts, layer, ef_construction);
                const std::size_t degree_limit = (layer == 0) ? 2 * M : M;
                for (std::size_t i = 0; i < std::min(M, starts.size()); ++i) {
                    const int neighbor = starts[i].second;
                    index.graph[id][layer].push_back(neighbor);
                    auto& reverse = index.graph[neighbor][layer];
                    reverse.push_back(id);
                    if (reverse.size() > degree_limit) {
                        // 목록이 가득 차면 그 노드에서 가장 먼 연결 하나를 지운다.
                        const auto distance = [&](int other) {
                            return Hit{squared_l2(index.vectors[neighbor], index.vectors[other]), other};
                        };
                        const auto farthest = std::max_element(reverse.begin(), reverse.end(),
                            [&](int a, int b) { return distance(a) < distance(b); });
                        reverse.erase(farthest);
                    }
                }
            }
        }
        if (level > top_level) {
            top_level = level;
            index.entry = id;
        }
    }
}
