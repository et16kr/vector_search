use vector_search::{
    data_dir, load_index,
    search::{flat, pq, rabitq},
    Result,
};
const MODES: [&str; 6] = [
    "knn",
    "ivf-flat",
    "hnsw-flat",
    "ivf-pq",
    "ivf-rabitq",
    "hnsw-rabitq",
];

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_else(|| "all".into());
    if mode == "--help" {
        println!("vector-search [all|{}]", MODES.join("|"));
        return Ok(());
    }
    if args.next().is_some() || (mode != "all" && !MODES.contains(&mode.as_str())) {
        return Err(format!("모드 하나를 선택하세요: all|{}", MODES.join("|")).into());
    }
    let dir = data_dir();
    let index = load_index::index(&dir.join("index.txt"))?;
    let queries = load_index::queries(&dir.join("queries.txt"))?;
    let k = 10;
    let answers = load_index::answers(
        &dir.join("knn_answers.txt"),
        queries.len(),
        index.vectors.len(),
        k,
    )?;
    let first = answers.first().ok_or("쿼리 파일이 비었습니다")?;
    let codes = if mode == "all" || ["ivf-pq", "ivf-rabitq", "hnsw-rabitq"].contains(&mode.as_str())
    {
        Some(load_index::quantized(
            &dir.join("quantized.txt"),
            index.vectors.len(),
        )?)
    } else {
        None
    };
    println!(
        "벡터 {}개, 8차원, 쿼리 {}개, k={k}",
        index.vectors.len(),
        queries.len()
    );
    print!("첫 쿼리 정답 ID:");
    for id in first {
        print!(" {id}");
    }
    println!();
    for name in MODES {
        if mode != "all" && name != mode {
            continue;
        }
        let mut matches = 0;
        for (i, q) in queries.iter().enumerate() {
            let hits = match name {
                "knn" => flat::knn(&index.vectors, q, k),
                "ivf-flat" => flat::ivf(&index, q, k, 2),
                "hnsw-flat" => flat::hnsw(&index, q, k, 16),
                "ivf-pq" => pq::ivf(&index, codes.as_ref().unwrap(), q, k, 2),
                "ivf-rabitq" => rabitq::ivf(&index, codes.as_ref().unwrap(), q, k, 2),
                "hnsw-rabitq" => rabitq::hnsw(&index, codes.as_ref().unwrap(), q, k, 16),
                _ => unreachable!(),
            };
            if i == 0 {
                print!("{name} 첫 쿼리:");
                for hit in &hits {
                    print!(" {}", hit.id);
                }
                println!();
            }
            matches += hits.iter().filter(|h| answers[i].contains(&h.id)).count();
        }
        let total = k * queries.len();
        println!(
            "{name} recall@{k} = {:.2}% ({matches}/{total})",
            100.0 * matches as f64 / total as f64
        );
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
