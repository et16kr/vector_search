// 샘플 파일을 다시 만드는 오프라인 도구. 검색 실행 파일과 별도로 빌드한다.
#include "builders.hpp"

#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>

namespace {
Vectors make_vectors(int count, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> coordinate(-1000, 1000);
    Vectors vectors(count);
    for (Vector& vector : vectors) {
        for (double& x : vector) {
            x = coordinate(rng) / 1000.0;
        }
    }
    return vectors;
}

void write_vectors(std::ostream& out, const char* label, const Vectors& rows) {
    out << label << ' ' << rows.size() << ' ' << Vector{}.size() << '\n';
    out << std::fixed << std::setprecision(3);
    for (const Vector& row : rows) {
        write_vector(out, row);
    }
}

void write_ids(std::ostream& out, const std::vector<int>& ids) {
    out << ids.size();
    for (int id : ids) {
        out << ' ' << id;
    }
    out << '\n';
}

void save_index(const Index& index) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open("data/index.txt");
    write_vectors(out, "VECTORS", index.vectors);
    out << "IVF " << index.centers.size() << '\n' << std::defaultfloat << std::setprecision(17);
    for (std::size_t c = 0; c < index.centers.size(); ++c) {
        write_vector(out, index.centers[c]);
        write_ids(out, index.lists[c]);
    }
    out << "HNSW " << index.entry << '\n';
    for (const auto& layers : index.graph) {
        out << layers.size() << '\n';
        for (const auto& neighbors : layers) {
            write_ids(out, neighbors);
        }
    }
    out.close();
}
}  // namespace

int main() {
    try {
        Index index;
        index.vectors = make_vectors(10000, 42);
        build_ivf(index);
        build_hnsw(index);
        save_index(index);
        save_quantized_index(index, "data/quantized.txt");
        const Vectors queries = make_vectors(1000, 99);

        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open("data/queries.txt");
        write_vectors(out, "QUERIES", queries);
        out.close();

        constexpr std::size_t k = 10;
        out.open("data/knn_answers.txt");
        out << "KNN_ANSWERS " << queries.size() << ' ' << k << '\n';
        for (const Vector& query : queries) {
            const Hits truth = search_knn(index.vectors, query, k);
            for (std::size_t rank = 0; rank < truth.size(); ++rank) {
                if (rank > 0) out << ' ';
                out << truth[rank].second;
            }
            out << '\n';
        }
        out.close();
    } catch (const std::exception& err) {
        std::cerr << "샘플 생성 실패: " << err.what() << '\n';
        return 1;
    }
}
