#include "builders.hpp"

#include <cmath>
#include <random>

namespace {
// 정규분포로 뽑은 행을 Gram-Schmidt로 직교화한다. 데이터와 쿼리는 이 행렬을 공유한다.
Rotation make_rotation(std::mt19937& rng) {
    std::normal_distribution<double> normal;
    Rotation basis;
    for (std::size_t i = 0; i < basis.size(); ++i) {
        Vector row;
        double length;
        do {
            for (double& x : row) x = normal(rng);
            for (std::size_t j = 0; j < i; ++j) {
                const double dot = std::inner_product(row.begin(), row.end(), basis[j].begin(), 0.0);
                for (std::size_t d = 0; d < row.size(); ++d) row[d] -= dot * basis[j][d];
            }
            length = std::sqrt(std::inner_product(row.begin(), row.end(), row.begin(), 0.0));
        } while (length < 1e-10);
        for (double& x : row) x /= length;
        basis[i] = row;
    }
    return basis;
}

RabitqCode encode(const Rotation& rotation, const Vector& residual_vector) {
    const auto rotated = rotate(rotation, residual_vector);
    RabitqCode code{};
    double l1 = 0;
    for (std::size_t d = 0; d < rotated.size(); ++d) {
        if (rotated[d] >= 0) code.signs |= (1u << d);
        l1 += std::abs(rotated[d]);
        code.norm_squared += rotated[d] * rotated[d];
    }
    code.scale = (l1 == 0) ? 0 : code.norm_squared / l1;
    return code;
}

}  // namespace

void build_rabitq(const Index& index, const Vectors& residuals, QuantizedIndex& codes) {
    std::mt19937 rng(37);
    codes.rotation = make_rotation(rng);
    codes.mean = {};
    for (const auto& vector : index.vectors) {
        for (std::size_t d = 0; d < vector.size(); ++d) codes.mean[d] += vector[d];
    }
    for (double& x : codes.mean) x /= index.vectors.size();
    for (std::size_t id = 0; id < index.vectors.size(); ++id) {
        codes.ivf_codes.push_back(encode(codes.rotation, residuals[id]));
        codes.graph_codes.push_back(encode(codes.rotation, residual(index.vectors[id], codes.mean)));
    }
}
