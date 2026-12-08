#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

using Vector = std::array<double, 8>;
using Vectors = std::vector<Vector>;
using Hit = std::pair<double, int>;  // (제곱 거리 또는 그 추정값, 벡터 ID)
using Hits = std::vector<Hit>;

struct Index {
    Vectors vectors;  // 행 번호가 벡터 ID
    Vectors centers;
    std::vector<std::vector<int>> lists;  // IVF: lists[중심 ID] = 벡터 ID 목록
    int entry = -1;
    std::vector<std::vector<std::vector<int>>> graph;  // HNSW: graph[ID][층] = 이웃 ID 목록
};

Index load_index(const std::string& path);
Vectors load_queries(const std::string& path);

using AnswerKey = std::vector<std::vector<int>>;  // 쿼리 순서대로 정확한 top-k ID
AnswerKey load_answers(const std::string& path, std::size_t queries, std::size_t vectors, std::size_t k);

Hits search_knn(const Vectors& vectors, const Vector& query, std::size_t k);
Hits search_ivf(const Index& index, const Vector& query, std::size_t k, std::size_t nprobe = 2);
Hits search_hnsw(const Index& index, const Vector& query, std::size_t k, std::size_t ef = 16);

// 검색과 오프라인 인덱스 생성에서 같은 거리 계산과 그래프 탐색을 사용한다.
double squared_l2(const Vector& left, const Vector& right);
void keep_nearest(Hits& hits, std::size_t k);
namespace hnsw {
using Score = std::function<double(int)>;
Hits search(const Index& index, const Score& score, std::size_t k, std::size_t ef);
Hits descend(const Index& index, const Score& score, int stop_level);
Hits search_layer(const Index& index, const Score& score, const Hits& starts,
                  int layer, std::size_t ef);
}
