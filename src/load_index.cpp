#include "quantization.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace {
std::ifstream open_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("파일을 열 수 없습니다: " + path);
    }
    return in;
}

void expect(std::istream& in, const std::string& label) {
    std::string actual;
    if (!(in >> actual) || actual != label) {
        throw std::runtime_error("파일에서 " + label + " 항목을 찾을 수 없습니다.");
    }
}

int read_count(std::istream& in) {
    int count;
    if (!(in >> count) || count < 0) {
        throw std::runtime_error("음이 아닌 정수가 필요합니다.");
    }
    return count;
}

Vector read_vector(std::istream& in) {
    Vector v;
    for (double& coordinate : v) {
        if (!(in >> coordinate)) {
            throw std::runtime_error("벡터 좌표를 읽을 수 없습니다.");
        }
    }
    return v;
}

Vectors read_vectors(std::istream& in, const std::string& label) {
    expect(in, label);
    const int count = read_count(in);
    if (read_count(in) != static_cast<int>(Vector{}.size())) {
        throw std::runtime_error("벡터 차원이 일치하지 않습니다.");
    }
    Vectors rows;
    for (int i = 0; i < count; ++i) {
        rows.push_back(read_vector(in));
    }
    return rows;
}

int read_id(std::istream& in, std::size_t vector_count) {
    const int id = read_count(in);
    if (static_cast<std::size_t>(id) >= vector_count) {
        throw std::runtime_error("벡터 ID가 범위를 벗어났습니다.");
    }
    return id;
}

std::vector<int> read_ids(std::istream& in, std::size_t vector_count) {
    const int count = read_count(in);
    std::vector<int> ids;
    for (int i = 0; i < count; ++i) {
        ids.push_back(read_id(in, vector_count));
    }
    return ids;
}
}  // namespace

Index load_index(const std::string& path) {
    auto in = open_file(path);
    Index index;
    index.vectors = read_vectors(in, "VECTORS");
    const auto n = index.vectors.size();

    expect(in, "IVF");
    const int nlist = read_count(in);
    for (int c = 0; c < nlist; ++c) {
        index.centers.push_back(read_vector(in));
        index.lists.push_back(read_ids(in, n));
    }

    expect(in, "HNSW");
    index.entry = read_id(in, n);
    index.graph.resize(n);
    for (auto& layers : index.graph) {
        const int count = read_count(in);
        if (count == 0) {
            throw std::runtime_error("HNSW 노드에 0층이 없습니다.");
        }
        for (int layer = 0; layer < count; ++layer) {
            layers.push_back(read_ids(in, n));
        }
    }
    for (const auto& layers : index.graph) {
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            for (int neighbor : layers[layer]) {
                if (layer >= index.graph[neighbor].size()) {
                    throw std::runtime_error("HNSW 간선이 존재하지 않는 층을 가리킵니다.");
                }
            }
        }
    }
    return index;
}

Vectors load_queries(const std::string& path) {
    auto in = open_file(path);
    return read_vectors(in, "QUERIES");
}

AnswerKey load_answers(const std::string& path, std::size_t queries, std::size_t vectors, std::size_t k) {
    auto in = open_file(path);
    expect(in, "KNN_ANSWERS");
    if (static_cast<std::size_t>(read_count(in)) != queries ||
        static_cast<std::size_t>(read_count(in)) != k) {
        throw std::runtime_error("답안지의 쿼리 수 또는 k가 다릅니다.");
    }
    AnswerKey answers(queries);
    for (auto& row : answers) {
        for (std::size_t i = 0; i < k; ++i) {
            const int id = read_id(in, vectors);
            if (std::find(row.begin(), row.end(), id) != row.end()) {
                throw std::runtime_error("답안지에 중복 ID가 있습니다.");
            }
            row.push_back(id);
        }
    }
    return answers;
}

static RabitqCode read_rabitq(std::istream& in) {
    const int signs = read_count(in);
    RabitqCode code{};
    if (signs > 255 || !(in >> code.norm_squared >> code.scale) ||
        !std::isfinite(code.norm_squared) || !std::isfinite(code.scale) ||
        code.norm_squared < 0 || code.scale < 0) {
        throw std::runtime_error("RaBitQ 코드 형식이 잘못되었습니다.");
    }
    code.signs = static_cast<std::uint8_t>(signs);
    return code;
}

QuantizedIndex load_quantized_index(const std::string& path, std::size_t vectors) {
    auto in = open_file(path);
    expect(in, "QUANTIZED_V1");
    if (static_cast<std::size_t>(read_count(in)) != vectors) {
        throw std::runtime_error("인덱스와 양자화 코드의 벡터 수가 다릅니다.");
    }
    QuantizedIndex codes;
    expect(in, "PQ_BOOKS");
    for (auto& book : codes.books) {
        for (auto& word : book) {
            if (!(in >> word[0] >> word[1])) throw std::runtime_error("PQ 코드북을 읽을 수 없습니다.");
        }
    }
    expect(in, "RABITQ_ROTATION");
    for (auto& row : codes.rotation) row = read_vector(in);
    expect(in, "MEAN");
    codes.mean = read_vector(in);
    expect(in, "CODES");
    for (std::size_t i = 0; i < vectors; ++i) {
        const int packed = read_count(in);
        if (packed > 65535) throw std::runtime_error("PQ 코드가 16비트를 초과합니다.");
        codes.pq_codes.push_back(static_cast<std::uint16_t>(packed));
        codes.ivf_codes.push_back(read_rabitq(in));
        codes.graph_codes.push_back(read_rabitq(in));
    }
    return codes;
}
