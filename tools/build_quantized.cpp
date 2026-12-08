#include "builders.hpp"

#include <fstream>
#include <iomanip>

namespace {
void write_code(std::ostream& out, const RabitqCode& code) {
    out << ' ' << static_cast<int>(code.signs) << ' ' << code.norm_squared << ' ' << code.scale;
}
}  // namespace

void save_quantized_index(const Index& index, const std::string& path) {
    const auto n = index.vectors.size();
    Vectors residuals(n);
    for (std::size_t c = 0; c < index.lists.size(); ++c) {
        for (int id : index.lists[c]) {
            residuals[id] = residual(index.vectors[id], index.centers[c]);
        }
    }
    QuantizedIndex codes{};
    build_pq(residuals, codes);
    build_rabitq(index, residuals, codes);

    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path);
    out << std::setprecision(17) << "QUANTIZED_V1 " << n << "\nPQ_BOOKS\n";
    for (const auto& book : codes.books) {
        for (const auto& word : book) out << word[0] << ' ' << word[1] << '\n';
    }
    out << "RABITQ_ROTATION\n";
    for (const auto& row : codes.rotation) {
        write_vector(out, row);
    }
    out << "MEAN\n";
    write_vector(out, codes.mean);
    out << "CODES\n";
    for (std::size_t id = 0; id < n; ++id) {
        out << codes.pq_codes[id];
        write_code(out, codes.ivf_codes[id]);
        write_code(out, codes.graph_codes[id]);
        out << '\n';
    }
    out.close();
}
