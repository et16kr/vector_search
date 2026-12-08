use std::{fs, path::PathBuf};
use vector_search::{
    build::{hnsw, ivf, pq, rabitq, save, Rng},
    residual, Index, Quantized, Result, Vector,
};

fn sample(count: usize, seed: u64) -> Vec<Vector> {
    let mut rng = Rng::new(seed);
    (0..count)
        .map(|_| std::array::from_fn(|_| ((rng.next_u64() % 2001) as i32 - 1000) as f64 / 1000.0))
        .collect()
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let dir = PathBuf::from(args.next().ok_or("사용법: build_index OUTPUT_DIR")?);
    if args.next().is_some() {
        return Err("출력 디렉터리 하나가 필요합니다".into());
    }
    fs::create_dir_all(&dir)?;
    let vectors = sample(10_000, 42);
    let queries = sample(1_000, 99);
    let (centers, lists) = ivf::build(&vectors);
    let graph = hnsw::build(&vectors);
    let index = Index {
        vectors,
        centers,
        lists,
        graph,
    };
    let mut residuals = vec![[0.0; 8]; index.vectors.len()];
    for (list, ids) in index.lists.iter().enumerate() {
        for &id in ids {
            residuals[id] = residual(&index.vectors[id], &index.centers[list]);
        }
    }

    let (books, packed) = pq::build(&residuals);
    let rotation = rabitq::rotation(&mut Rng::new(37));
    let mut mean = [0.0; 8];
    for vector in &index.vectors {
        for (sum, x) in mean.iter_mut().zip(vector) {
            *sum += x;
        }
    }
    for sum in &mut mean {
        *sum /= index.vectors.len() as f64;
    }
    let ivf = residuals
        .iter()
        .map(|r| rabitq::encode(&rotation, r))
        .collect();
    let hnsw = index
        .vectors
        .iter()
        .map(|x| rabitq::encode(&rotation, &residual(x, &mean)))
        .collect();
    let codes = Quantized {
        books,
        packed,
        rotation,
        mean,
        ivf,
        hnsw,
    };
    save::index(&dir, &index)?;
    save::quantized(&dir, &codes)?;
    save::queries_and_answers(&dir, &index.vectors, &queries, 10)?;
    println!(
        "{}에 벡터 10000개, 쿼리 1000개, top-10 답안지를 저장했습니다.",
        dir.display()
    );
    Ok(())
}
