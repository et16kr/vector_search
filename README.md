# C++과 Rust로 읽는 벡터 검색

8차원 벡터 **10,000개**에서 쿼리 **1,000개**의 최근접 이웃 10개를 찾는 C++17 및 Rust 예제다. 후보를 고르는 방법(완전탐색, IVF, HNSW)과 후보까지의 거리를 계산하는 방법(Flat, PQ, RaBitQ)을 바꿔 같은 답안지로 비교한다. 표준 라이브러리만 사용한다.

## 실행

WSL이나 Linux에서 저장소 루트로 이동해 실행한다. 학습된 인덱스, 쿼리, 답안지가 포함되어 있다.

```sh
make run            # C++로 여섯 모드 실행
make ivf-pq         # IVF-PQ 한 모드만 실행
make hnsw-rabitq    # HNSW-RaBitQ 한 모드만 실행
make rust-run       # Rust로 여섯 모드 실행
make rust-run MODE=ivf-pq   # Rust로 IVF-PQ만 실행
make clean          # C++ 실행 파일과 Rust 빌드 디렉터리 정리
```

개별 타깃은 `knn`, `ivf-flat`, `hnsw-flat`, `ivf-pq`, `ivf-rabitq`, `hnsw-rabitq`다. `make`로 빌드한 뒤 `./vector_search ivf-pq`처럼 실행해도 된다. `make sample`은 고정 시드로 `data/`의 네 파일을 다시 생성한다.

Rust는 Cargo로 빌드한다. `cd rust && cargo run --release -- ivf-pq`로도 같은 샘플을 읽을 수 있다. 각 언어에서 먼저 읽을 파일은 아래와 같다.

| 읽을 내용 | C++ | Rust |
| --- | --- | --- |
| 실행 및 채점 | [main.cpp](cpp/src/main.cpp) | [main.rs](rust/src/main.rs) |
| 인덱스·답안지 로드 | [load_index.cpp](cpp/src/load_index.cpp) | [load_index.rs](rust/src/load_index.rs) |
| k-NN, IVF-Flat, HNSW-Flat | [search_index.cpp](cpp/src/search/search_index.cpp) | [flat.rs](rust/src/search/flat.rs), [hnsw.rs](rust/src/search/hnsw.rs) |
| IVF-PQ | [search_pq.cpp](cpp/src/search/search_pq.cpp) | [pq.rs](rust/src/search/pq.rs) |
| IVF-RaBitQ, HNSW-RaBitQ | [search_rabitq.cpp](cpp/src/search/search_rabitq.cpp) | [rabitq.rs](rust/src/search/rabitq.rs) |

두 구현은 저장소 루트의 `data/`를 공유한다. Rust에서 샘플 생성까지 실습하려면 `make rust-sample`을 실행한다. Rust 생성기는 SplitMix64, C++ 생성기는 MT19937을 사용하므로 새 샘플의 벡터와 학습 결과는 달라진다. 생성 파일의 형식은 같아서 양쪽 검색기로 열 수 있다.

```sh
make rust-sample
VECTOR_DATA_DIR=build/rust-sample/data make rust-run
make cpp
(cd build/rust-sample && ../../vector_search all)
```

## 검색 코드부터 읽기

| 실행 모드 | 어떤 벡터를 살펴보나 | 무엇으로 순위를 매기나 |
| --- | --- | --- |
| `knn` | 모든 벡터 | 원본 8차원 좌표의 제곱 거리 |
| `ivf-flat` | 쿼리에 가까운 중심 2개의 목록 | 원본 좌표의 제곱 거리 |
| `hnsw-flat` | 층별 그래프에서 방문한 이웃 | 원본 좌표의 제곱 거리 |
| `ivf-pq` | IVF 목록 2개 | 4개 부분 공간의 거리표 합 |
| `ivf-rabitq` | IVF 목록 2개 | 목록 중심 기준 1비트 RaBitQ 추정 거리 |
| `hnsw-rabitq` | HNSW 그래프에서 방문한 이웃 | 전체 평균 기준 1비트 RaBitQ 추정 거리 |

1. [search_index.cpp](cpp/src/search/search_index.cpp)의 `search_knn`은 각 행의 거리를 계산하고 `(거리, ID)`로 정렬한다. `search_ivf`는 같은 계산을 선택한 목록 안에서만 수행한다. 전체 32개 목록을 검사하면 IVF-Flat과 k-NN의 결과가 같아진다.
2. 같은 파일의 `hnsw::descend`는 최상층의 진입점에서 시작해 각 층에서 더 가까운 노드로 이동한다. `search_layer`의 `pending`은 **다음에 방문할 가장 가까운 후보**, `best`는 **현재 결과에서 가장 먼 후보**를 맨 위에 둔다. 0층에서는 좋은 후보를 최대 16개 보관한 뒤 10개를 꺼낸다. 방문 노드 수는 16개를 넘을 수 있다.
3. [search_pq.cpp](cpp/src/search/search_pq.cpp)의 `search_ivf_pq`는 먼저 쿼리에서 목록 중심을 뺀다. 이 8차원 잔차를 두 좌표씩 나눠, 블록마다 16개 대표점까지의 제곱 거리를 표로 만든다. 데이터 벡터 하나의 코드는 대표점 번호 4개를 담은 16비트다. 예를 들어 번호가 `[3, 0, 12, 5]`라면 `table[0][3] + table[1][0] + table[2][12] + table[3][5]`가 추정 거리다. [Faiss의 IVF-PQ 정의](https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexIVFPQ.html)
4. [search_rabitq.cpp](cpp/src/search/search_rabitq.cpp)의 `prepare`는 쿼리 잔차를 데이터와 같은 직교 행렬로 회전한다. `estimate`는 데이터의 부호 비트에 따라 회전된 쿼리 좌표를 더하거나 빼고, 벡터별 보정계수를 곱해 내적을 추정한다. IVF에서는 선택한 각 목록에서 이 점수를 계산한다. HNSW에서는 **상위 층 이동부터 0층 후보 선택까지** 이 점수를 쓴다. [RaBitQ의 거리 추정식](https://vectordb-ntu.github.io/RaBitQ-Library/rabitq/estimator/)

## 인덱스는 어떻게 만드나

| C++ 생성 코드 | Rust 생성 코드 | 확인할 내용 |
| --- | --- | --- |
| [build_index.cpp](cpp/tools/build_index.cpp) | [build_index.rs](rust/src/bin/build_index.rs) | 원본 벡터 생성, IVF와 그래프 생성 호출, 파일 저장, 별도 쿼리 생성, 완전탐색 답안 작성. k-NN은 원본 벡터 배열을 그대로 쓴다. |
| [kmeans.hpp](cpp/tools/kmeans.hpp) | [kmeans.rs](rust/src/build/kmeans.rs) | Lloyd 알고리즘. 초기 점을 고르고, 각 점을 가까운 중심에 배정하고, 배정된 점들의 평균으로 중심을 옮긴다. 빈 군집은 이전 중심을 유지한다. |
| [build_ivf.cpp](cpp/tools/build_ivf.cpp) | [ivf.rs](rust/src/build/ivf.rs) | 8차원 벡터에서 중심 32개를 6회 반복으로 학습하고, 마지막 중심에 맞춰 ID 목록을 만든다. 세 IVF 모드가 이 목록을 공유한다. |
| [build_hnsw.cpp](cpp/tools/build_hnsw.cpp) | [hnsw.rs](rust/src/build/hnsw.rs) | 새 노드가 한 층 더 올라갈 확률은 1/6이다. 기존 그래프를 탐색해 얻은 후보 중 가까운 노드를 최대 6개 연결한다. 이웃 한도는 0층 12개, 상위 층 6개다. 두 HNSW 모드가 이 그래프를 공유한다. |
| [build_pq.cpp](cpp/tools/build_pq.cpp) | [pq.rs](rust/src/build/pq.rs) | 목록 중심을 뺀 잔차에서 블록별로 2차원 k-means를 학습한다. 가장 가까운 대표점 번호 하나를 4비트로 저장한다. |
| [build_rabitq.cpp](cpp/tools/build_rabitq.cpp) | [rabitq.rs](rust/src/build/rabitq.rs) | 정규분포로 만든 행들을 직교화해 회전 행렬을 얻는다. 회전한 잔차의 부호 8개를 한 바이트에 담고, 벡터별 길이 정보와 보정계수를 함께 저장한다. |

RaBitQ 코드를 한 벡터만 따라가려면 생성기의 `encode`와 검색의 `estimate`를 나란히 보면 된다. 회전된 데이터 잔차를 `r`, 회전된 쿼리 잔차를 `u`라 할 때, 생성기는 `scale = ||r||² / sum(abs(r))`를 저장한다. 잔차가 0이면 계수도 0이다. 검색 점수는 `||u||² + ||r||² - 2 × scale × dot(sign(r), u)`다. 이 예제는 추정 점수 순서 그대로 10개를 반환한다. [RaBitQ 논문](https://arxiv.org/abs/2405.12497)

## 답안지와 recall@10

[data/knn_answers.txt](data/knn_answers.txt)의 첫 줄은 `KNN_ANSWERS 1000 10`이다. 다음 줄부터 쿼리 파일의 순서대로 이웃 ID 10개가 가까운 순서로 적혀 있다. 데이터 벡터 ID와 쿼리 번호는 각각 0부터 시작한다. 첫 쿼리는 다음처럼 손으로 비교할 수 있다.

```text
k-NN 답안   2113 7536 3539 391 7328 4748 7880 9183  916 2608
HNSW-Flat   2113 7536 3539 391 7328 4748 7880  916 2608 4390
```

HNSW-Flat은 ID 9183을 놓치고 ID 4390을 반환했다. 순서가 바뀐 916과 2608도 정답에 포함되므로 첫 쿼리의 recall@10은 **9/10**이다. 전체 값은 쿼리별로 겹치는 ID 수를 합해 **1,000 × 10**으로 나눈다. 개별 모드에서도 저장된 답안지를 읽어 같은 방식으로 계산한다.

| 모드 | 정답 ID 적중 수 / 10,000 | recall@10 |
| --- | ---: | ---: |
| knn | 10,000 | 100.00% |
| ivf-flat | 7,720 | 77.20% |
| hnsw-flat | 9,133 | 91.33% |
| ivf-pq | 5,213 | 52.13% |
| ivf-rabitq | 2,538 | 25.38% |
| hnsw-rabitq | 604 | 6.04% |

위 수치는 두 언어에서 저장소의 같은 8차원 샘플과 고정 파라미터로 측정한 결과다. IVF에서는 선택한 목록 밖에 있는 정답을 놓칠 수 있다. HNSW-RaBitQ에서는 추정 거리의 오차가 다음 방문 노드와 최종 순위 양쪽에 영향을 준다.

## 파일 구성

```text
cpp/src/                 C++ 실행·로딩 코드와 search/ 검색 구현
cpp/include/             C++ 인덱스 구조와 함수 선언
cpp/tools/               C++ k-means와 인덱스 생성
rust/src/                Rust 실행·로딩 코드와 공통 자료 구조
rust/src/search/         Rust Flat, PQ, RaBitQ 검색
rust/src/build/          Rust k-means와 인덱스 생성
rust/src/bin/            Rust 샘플 생성 실행 파일의 진입점
data/index.txt           원본 벡터, IVF 목록과 중심, HNSW 그래프
data/quantized.txt       PQ 코드북, 회전 행렬, 벡터별 PQ·RaBitQ 코드
data/queries.txt         1,000개의 쿼리 벡터
data/knn_answers.txt     쿼리별 정확한 상위 10개 ID
```

샘플 파일은 숫자를 직접 확인할 수 있는 텍스트 형식이며, 네 파일을 합해 약 2.1 MiB다.
