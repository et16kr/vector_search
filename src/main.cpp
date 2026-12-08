#include "quantization.hpp"

#include <algorithm>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
struct Method {
    std::string name;
    bool quantized;
    std::function<Hits(const Vector&)> search;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        constexpr std::size_t k = 10;
        Index index;
        QuantizedIndex codes{};
        const std::vector<Method> methods{
            {"knn", false, [&](const Vector& q) { return search_knn(index.vectors, q, k); }},
            {"ivf-flat", false, [&](const Vector& q) { return search_ivf(index, q, k); }},
            {"hnsw-flat", false, [&](const Vector& q) { return search_hnsw(index, q, k); }},
            {"ivf-pq", true, [&](const Vector& q) { return search_ivf_pq(index, codes, q, k); }},
            {"ivf-rabitq", true, [&](const Vector& q) { return search_ivf_rabitq(index, codes, q, k); }},
            {"hnsw-rabitq", true, [&](const Vector& q) { return search_hnsw_rabitq(index, codes, q, k); }},
        };
        const std::string mode = argc > 1 ? argv[1] : "all";
        const auto selected = [&](const Method& m) { return mode == "all" || mode == m.name; };
        if (argc > 2 || std::none_of(methods.begin(), methods.end(), selected)) {
            std::cerr << "사용법: ./vector_search [all";
            for (const auto& m : methods) std::cerr << '|' << m.name;
            std::cerr << "]\n";
            return mode == "--help" && argc == 2 ? 0 : 1;
        }
        index = load_index("data/index.txt");
        const auto queries = load_queries("data/queries.txt");
        const auto answers = load_answers("data/knn_answers.txt", queries.size(), index.vectors.size(), k);
        if (std::any_of(methods.begin(), methods.end(), [&](const Method& m) { return selected(m) && m.quantized; })) {
            codes = load_quantized_index("data/quantized.txt", index.vectors.size());
        }
        if (queries.empty()) throw std::runtime_error("쿼리 파일이 비었습니다.");
        std::cout << "벡터 " << index.vectors.size() << "개, " << Vector{}.size()
                  << "차원, 쿼리 " << queries.size() << "개, k=" << k << "\n첫 쿼리 정답 ID:";
        for (int id : answers.front()) std::cout << ' ' << id;
        std::cout << '\n';
        for (const auto& method : methods) {
            if (!selected(method)) continue;
            std::size_t matches = 0;
            for (std::size_t i = 0; i < queries.size(); ++i) {
                const Hits hits = method.search(queries[i]);
                if (i == 0) {
                    std::cout << method.name << " 첫 쿼리:";
                    for (const Hit& hit : hits) std::cout << ' ' << hit.second;
                    std::cout << '\n';
                }
                for (const Hit& hit : hits) {
                    const auto& truth = answers[i];
                    if (std::find(truth.begin(), truth.end(), hit.second) != truth.end()) ++matches;
                }
            }
            const auto total = queries.size() * k;
            std::cout << method.name << " recall@" << k << " = " << std::fixed << std::setprecision(2)
                      << 100.0 * matches / total << "% (" << matches << '/' << total << ")\n";
        }
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
}
