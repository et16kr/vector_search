CXX := g++
CPPFLAGS := -Iinclude
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wpedantic

SEARCH := src/search/search_index.cpp src/search/search_pq.cpp src/search/search_rabitq.cpp
BUILDERS := tools/build_index.cpp tools/build_ivf.cpp tools/build_hnsw.cpp tools/build_pq.cpp tools/build_rabitq.cpp tools/build_quantized.cpp
HEADERS := include/index.hpp include/quantization.hpp
MODES := knn ivf-flat hnsw-flat ivf-pq ivf-rabitq hnsw-rabitq

vector_search: src/main.cpp src/load_index.cpp $(SEARCH) $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(filter %.cpp,$^) -o $@

.PHONY: run sample clean $(MODES)
run: vector_search
	./vector_search all

$(MODES): vector_search
	./vector_search $@

build_index: $(BUILDERS) src/search/search_index.cpp tools/kmeans.hpp tools/builders.hpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(filter %.cpp,$^) -o $@

sample: build_index
	mkdir -p data
	./build_index

clean:
	$(RM) vector_search build_index
