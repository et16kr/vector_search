#pragma once

#include <algorithm>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

// Point는 고정 차원 좌표 배열이다. IVF는 8차원, PQ는 2차원 배열을 전달한다.
template <typename Point, typename Centers>
int nearest_center(const Point& point, const Centers& centers) {
    double best_distance = std::numeric_limits<double>::infinity();
    int best = 0;
    for (int c = 0; c < static_cast<int>(centers.size()); ++c) {
        double distance = 0;
        for (std::size_t d = 0; d < point.size(); ++d) {
            const double diff = point[d] - centers[c][d];
            distance += diff * diff;
        }
        if (distance < best_distance) {
            best_distance = distance;
            best = c;
        }
    }
    return best;
}

template <typename Point>
std::vector<Point> train_kmeans(const std::vector<Point>& rows, std::size_t k,
                                int iterations, std::mt19937& rng) {
    if (k == 0 || k > rows.size()) throw std::invalid_argument("k-means 중심 개수 오류");
    // 1. 서로 다른 행 k개를 뽑아 중심으로 시작한다.
    std::vector<std::size_t> ids(rows.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<Point> centers;
    for (std::size_t i = 0; i < k; ++i) centers.push_back(rows[ids[i]]);

    for (int step = 0; step < iterations; ++step) {
        std::vector<Point> sums(k, Point{});
        std::vector<int> counts(k, 0);
        // 2. 각 점을 가장 가까운 중심에 배정하고 좌표별 합을 구한다.
        for (const auto& point : rows) {
            const int c = nearest_center(point, centers);
            ++counts[c];
            for (std::size_t d = 0; d < point.size(); ++d) sums[c][d] += point[d];
        }
        // 3. 각 군집의 평균으로 중심을 옮긴다. 빈 군집은 이전 중심을 유지한다.
        for (std::size_t c = 0; c < k; ++c) {
            if (counts[c] == 0) continue;
            for (std::size_t d = 0; d < centers[c].size(); ++d) {
                centers[c][d] = sums[c][d] / counts[c];
            }
        }
    }
    return centers;
}
