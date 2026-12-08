#include "quantization.hpp"

// IVF-PQ: 목록마다 쿼리 잔차의 거리표를 만들고, 벡터당 네 항목을 더한다.
Hits search_ivf_pq(const Index& index, const QuantizedIndex& codes, const Vector& query,
                   std::size_t k, std::size_t nprobe) {
    Hits hits;
    for (const Hit& center : search_knn(index.centers, query, nprobe)) {
        const int list = center.second;
        const Vector local_query = residual(query, index.centers[list]);
        std::array<std::array<double, pq_words>, pq_blocks> table;
        for (int block = 0; block < pq_blocks; ++block) {
            for (int word = 0; word < pq_words; ++word) {
                table[block][word] = block_distance(local_query, block, codes.books[block][word]);
            }
        }

        for (int id : index.lists[list]) {
            const auto code = codes.pq_codes[id];
            double distance = 0;
            for (int block = 0; block < pq_blocks; ++block) {
                const int word = (code >> (4 * block)) & 0xf;
                distance += table[block][word];
            }
            hits.emplace_back(distance, id);
        }
    }
    keep_nearest(hits, k);
    return hits;
}
