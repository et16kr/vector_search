CXX := g++
CPPFLAGS := -Icpp/include
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wpedantic

SEARCH := $(addprefix cpp/src/search/,search_index.cpp search_pq.cpp search_rabitq.cpp)
BUILDERS := $(addprefix cpp/tools/,build_index.cpp build_ivf.cpp build_hnsw.cpp build_pq.cpp build_rabitq.cpp build_quantized.cpp)
HEADERS := cpp/include/index.hpp cpp/include/quantization.hpp
MODES := knn ivf-flat hnsw-flat ivf-pq ivf-rabitq hnsw-rabitq

vector_search: cpp/src/main.cpp cpp/src/load_index.cpp $(SEARCH) $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(filter %.cpp,$^) -o $@

.PHONY: run sample clean $(MODES)
run: vector_search
	./vector_search all

$(MODES): vector_search
	./vector_search $@

build_index: $(BUILDERS) cpp/src/search/search_index.cpp cpp/tools/kmeans.hpp cpp/tools/builders.hpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(filter %.cpp,$^) -o $@

sample: build_index
	mkdir -p data
	./build_index

clean:
	$(RM) vector_search build_index
	$(RM) -r rust/target

MODE ?= all
CARGO ?= cargo
.PHONY: cpp rust rust-run rust-sample
cpp: vector_search

rust:
	$(CARGO) build --release --locked --manifest-path rust/Cargo.toml --bins

rust-run: rust
	./rust/target/release/vector-search $(MODE)

rust-sample: rust
	./rust/target/release/build_index build/rust-sample/data
