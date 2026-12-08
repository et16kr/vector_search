#pragma once

#include "index.hpp"
#include <cstdint>
#include <numeric>

constexpr int pq_blocks = 4;
constexpr int pq_words = 16;
using Subvector = std::array<double, 2>;
using Codebook = std::array<Subvector, pq_words>;
using Rotation = std::array<Vector, 8>;
static_assert(pq_blocks * Subvector{}.size() == Vector{}.size());

struct RabitqCode {
    std::uint8_t signs;    // 회전된 잔차의 좌표별 부호
    double norm_squared;   // 잔차 길이의 제곱
    double scale;          // norm_squared / 회전된 잔차의 L1 노름
};

struct QuantizedIndex {
    std::array<Codebook, pq_blocks> books;
    std::vector<std::uint16_t> pq_codes;  // 4비트 코드 4개를 묶은 값
    Rotation rotation;
    Vector mean;
    std::vector<RabitqCode> ivf_codes;    // 목록 중심 기준
    std::vector<RabitqCode> graph_codes;  // 전체 평균 기준
};

inline Vector residual(const Vector& vector, const Vector& center) {
    Vector result;
    for (std::size_t d = 0; d < result.size(); ++d) result[d] = vector[d] - center[d];
    return result;
}

inline Vector rotate(const Rotation& rotation, const Vector& vector) {
    Vector result;
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = std::inner_product(rotation[i].begin(), rotation[i].end(), vector.begin(), 0.0);
    }
    return result;
}

inline double block_distance(const Vector& vector, int block, const Subvector& word) {
    const double dx = vector[2 * block] - word[0];
    const double dy = vector[2 * block + 1] - word[1];
    return dx * dx + dy * dy;
}

QuantizedIndex load_quantized_index(const std::string& path, std::size_t vectors);
Hits search_ivf_pq(const Index& index, const QuantizedIndex& codes, const Vector& query,
                   std::size_t k, std::size_t nprobe = 2);
Hits search_ivf_rabitq(const Index& index, const QuantizedIndex& codes, const Vector& query,
                       std::size_t k, std::size_t nprobe = 2);
Hits search_hnsw_rabitq(const Index& index, const QuantizedIndex& codes, const Vector& query,
                        std::size_t k, std::size_t ef = 16);
