#include "builders.hpp"
#include "kmeans.hpp"

void build_ivf(Index& index) {
    std::mt19937 rng(17);
    index.centers = train_kmeans(index.vectors, 32, 6, rng);
    index.lists.assign(index.centers.size(), {});
    for (int id = 0; id < static_cast<int>(index.vectors.size()); ++id) {
        const int center = nearest_center(index.vectors[id], index.centers);
        index.lists[center].push_back(id);
    }
}
