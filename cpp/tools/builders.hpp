#pragma once

#include "quantization.hpp"
#include <ostream>

inline void write_vector(std::ostream& out, const Vector& vector) {
    for (std::size_t d = 0; d < vector.size(); ++d) {
        if (d > 0) out << ' ';
        out << vector[d];
    }
    out << '\n';
}

void build_ivf(Index& index);
void build_hnsw(Index& index);
void save_quantized_index(const Index& index, const std::string& path);
void build_pq(const Vectors& residuals, QuantizedIndex& codes);
void build_rabitq(const Index& index, const Vectors& residuals, QuantizedIndex& codes);
