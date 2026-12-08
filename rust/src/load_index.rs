use crate::{Graph, Index, Quantized, RabitqCode, Result, Vector};
use std::{
    fmt::Display,
    fs,
    path::Path,
    str::{FromStr, SplitWhitespace},
};

struct Tokens<'a>(SplitWhitespace<'a>);

impl<'a> Tokens<'a> {
    fn next(&mut self) -> Result<&'a str> {
        self.0
            .next()
            .ok_or_else(|| "파일이 중간에 끝났습니다".into())
    }

    fn expect(&mut self, label: &str) -> Result<()> {
        if self.next()? != label {
            return Err(format!("{label} 항목이 필요합니다").into());
        }
        Ok(())
    }

    fn number<T: FromStr>(&mut self) -> Result<T>
    where
        T::Err: Display,
    {
        let text = self.next()?;
        text.parse().map_err(|e| format!("숫자 {text}: {e}").into())
    }

    fn vector<const D: usize>(&mut self) -> Result<[f64; D]> {
        let mut row = [0.0; D];
        for x in &mut row {
            *x = self.number::<f64>()?;
            if !x.is_finite() {
                return Err("좌표가 유한수가 아닙니다".into());
            }
        }
        Ok(row)
    }

    fn rows(&mut self, label: &str) -> Result<Vec<Vector>> {
        self.expect(label)?;
        let count = self.number::<usize>()?;
        if self.number::<usize>()? != 8 {
            return Err("8차원 벡터가 필요합니다".into());
        }
        (0..count).map(|_| self.vector()).collect()
    }

    fn id(&mut self, n: usize) -> Result<usize> {
        let id = self.number()?;
        if id >= n {
            return Err("벡터 ID가 범위를 벗어났습니다".into());
        }
        Ok(id)
    }

    fn list(&mut self, n: usize) -> Result<Vec<usize>> {
        (0..self.number::<usize>()?).map(|_| self.id(n)).collect()
    }

    fn code(&mut self) -> Result<RabitqCode> {
        let signs = self.number()?;
        let [norm_squared, scale] = self.vector()?;
        if norm_squared < 0.0 || scale < 0.0 {
            return Err("RaBitQ 계수는 음수가 될 수 없습니다".into());
        }
        Ok(RabitqCode {
            signs,
            norm_squared,
            scale,
        })
    }
}

pub fn index(path: &Path) -> Result<Index> {
    let text = fs::read_to_string(path)?;
    let mut t = Tokens(text.split_whitespace());
    let vectors = t.rows("VECTORS")?;
    let n = vectors.len();
    t.expect("IVF")?;
    let mut centers = vec![];
    let mut lists = vec![];
    for _ in 0..t.number::<usize>()? {
        centers.push(t.vector()?);
        lists.push(t.list(n)?);
    }
    t.expect("HNSW")?;
    let entry = Some(t.id(n)?);
    let mut links = vec![];
    for _ in 0..n {
        let levels = t.number::<usize>()?;
        if levels == 0 {
            return Err("HNSW 노드에 0층이 없습니다".into());
        }
        let node = (0..levels).map(|_| t.list(n)).collect::<Result<Vec<_>>>()?;
        links.push(node);
    }
    for node in &links {
        for (layer, neighbors) in node.iter().enumerate() {
            if neighbors.iter().any(|&id| links[id].len() <= layer) {
                return Err("그래프 간선의 대상 층이 없습니다".into());
            }
        }
    }
    Ok(Index {
        vectors,
        centers,
        lists,
        graph: Graph { entry, links },
    })
}

pub fn queries(path: &Path) -> Result<Vec<Vector>> {
    let text = fs::read_to_string(path)?;
    Tokens(text.split_whitespace()).rows("QUERIES")
}

pub fn answers(path: &Path, queries: usize, n: usize, k: usize) -> Result<Vec<Vec<usize>>> {
    let text = fs::read_to_string(path)?;
    let mut t = Tokens(text.split_whitespace());
    t.expect("KNN_ANSWERS")?;
    if t.number::<usize>()? != queries || t.number::<usize>()? != k {
        return Err("답안지 크기 불일치".into());
    }
    let mut rows = Vec::new();
    for _ in 0..queries {
        let mut row = Vec::new();
        for _ in 0..k {
            let id = t.id(n)?;
            if row.contains(&id) {
                return Err("답안지에 중복 ID가 있습니다".into());
            }
            row.push(id);
        }
        rows.push(row);
    }
    Ok(rows)
}

pub fn quantized(path: &Path, n: usize) -> Result<Quantized> {
    let text = fs::read_to_string(path)?;
    let mut t = Tokens(text.split_whitespace());
    t.expect("QUANTIZED_V1")?;
    if t.number::<usize>()? != n {
        return Err("양자화 인덱스 크기 불일치".into());
    }
    t.expect("PQ_BOOKS")?;
    let mut books = [[[0.0; 2]; 16]; 4];
    for book in &mut books {
        for word in book {
            *word = t.vector()?;
        }
    }
    t.expect("RABITQ_ROTATION")?;
    let mut rotation = [[0.0; 8]; 8];
    for row in &mut rotation {
        *row = t.vector()?;
    }
    t.expect("MEAN")?;
    let mean = t.vector()?;
    t.expect("CODES")?;
    let (mut packed, mut ivf, mut hnsw) = (vec![], vec![], vec![]);
    for _ in 0..n {
        packed.push(t.number()?);
        ivf.push(t.code()?);
        hnsw.push(t.code()?);
    }
    Ok(Quantized {
        books,
        packed,
        rotation,
        mean,
        ivf,
        hnsw,
    })
}
