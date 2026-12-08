# 프로젝트 작업 안내

이 저장소는 C++17로 검색 알고리즘과 인덱스 생성을 직접 읽는 학습 예제다. 빌드와 실행은 저장소 루트에서 수행한다.

## 코드 위치

- 검색 동작은 `src/search/`, 파일 읽기는 `src/load_index.cpp`, 실행과 채점은 `src/main.cpp`에 둔다.
- 인덱스 생성은 `tools/`에 둔다. IVF 중심과 PQ 코드북 학습은 `tools/kmeans.hpp`의 Lloyd 구현을 공유한다. HNSW 그래프 순회는 거리 계산 함수를 받아 Flat과 RaBitQ가 같은 절차를 사용한다.
- 공개 함수와 자료 구조는 `include/`에서 확인한다. 검색과 생성이 같은 코드 레이아웃 및 벡터 ID 규칙을 사용해야 한다.

## 빌드와 확인

```sh
make clean
make run
make ivf-pq
make hnsw-rabitq
```

`make clean`은 두 실행 파일을 지운다. `make run`은 저장된 샘플을 읽어 여섯 모드를 비교한다. 각 모드 이름도 Make 타깃으로 쓸 수 있다.

데이터나 생성기를 변경해 샘플을 갱신할 때는 `make sample`로 네 데이터 파일을 함께 생성한다. `data/knn_answers.txt`에는 각 쿼리의 정확한 이웃 ID를 제곱 거리, ID 순서로 저장한다. `make knn`의 결과가 10,000/10,000인지 확인하고, 샘플이나 검색 결과가 달라지면 README의 첫 쿼리 예시와 recall 표를 해당 실행 결과로 갱신한다.
