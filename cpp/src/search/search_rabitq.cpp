#include "quantization.hpp"

namespace {
struct RotatedQuery {
    Vector coordinates;
    double norm_squared;
};

RotatedQuery prepare(const Rotation& rotation, const Vector& query, const Vector& center) {
    return {rotate(rotation, residual(query, center)), squared_l2(query, center)};
}

// 잔차 내적을 부호 비트와 보정계수로 추정해서 ||q-c||² + ||x-c||² - 2·내적을 계산한다.
double estimate(const RotatedQuery& query, const RabitqCode& code) {
    double signed_sum = 0;
    for (std::size_t d = 0; d < query.coordinates.size(); ++d) {
        const bool positive = (code.signs >> d) & 1;
        signed_sum += positive ? query.coordinates[d] : -query.coordinates[d];
    }
    return query.norm_squared + code.norm_squared - 2 * code.scale * signed_sum;
}
}  // namespace

Hits search_ivf_rabitq(const Index& index, const QuantizedIndex& codes, const Vector& query,
                       std::size_t k, std::size_t nprobe) {
    Hits hits;
    for (const Hit& center : search_knn(index.centers, query, nprobe)) {
        const int list = center.second;
        const auto local_query = prepare(codes.rotation, query, index.centers[list]);
        for (int id : index.lists[list]) {
            hits.emplace_back(estimate(local_query, codes.ivf_codes[id]), id);
        }
    }
    keep_nearest(hits, k);
    return hits;
}

Hits search_hnsw_rabitq(const Index& index, const QuantizedIndex& codes, const Vector& query,
                        std::size_t k, std::size_t ef) {
    const auto global_query = prepare(codes.rotation, query, codes.mean);
    const auto score = [&](int id) { return estimate(global_query, codes.graph_codes[id]); };
    return hnsw::search(index, score, k, ef);  // 상위 층 이동과 0층 후보 선택 모두 추정 거리를 사용
}
