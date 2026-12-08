#include "builders.hpp"
#include "kmeans.hpp"

void build_pq(const Vectors& residuals, QuantizedIndex& codes) {
    std::mt19937 rng(31);
    codes.pq_codes.assign(residuals.size(), 0);
    for (int block = 0; block < pq_blocks; ++block) {
        std::vector<Subvector> rows;
        for (const auto& row : residuals) {
            rows.push_back({row[2 * block], row[2 * block + 1]});
        }
        const auto words = train_kmeans(rows, pq_words, 6, rng);
        std::copy(words.begin(), words.end(), codes.books[block].begin());
        for (std::size_t id = 0; id < rows.size(); ++id) {
            const int word = nearest_center(rows[id], words);
            codes.pq_codes[id] |= word << (4 * block);
        }
    }
}
