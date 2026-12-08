use crate::{search::flat::knn, Index, Quantized, RabitqCode, Vector};
use std::{
    fmt::Display,
    fs::File,
    io::{self, BufWriter, Write},
    path::Path,
};

fn row<T: Display>(out: &mut impl Write, values: &[T]) -> io::Result<()> {
    for (i, value) in values.iter().enumerate() {
        if i > 0 {
            write!(out, " ")?;
        }
        write!(out, "{value}")?;
    }
    writeln!(out)
}

fn ids(out: &mut impl Write, list: &[usize]) -> io::Result<()> {
    write!(out, "{}", list.len())?;
    for id in list {
        write!(out, " {id}")?;
    }
    writeln!(out)
}

fn vectors(out: &mut impl Write, label: &str, rows: &[Vector]) -> io::Result<()> {
    writeln!(out, "{label} {} 8", rows.len())?;
    for values in rows {
        row(out, values)?;
    }
    Ok(())
}

pub fn index(dir: &Path, index: &Index) -> io::Result<()> {
    let mut out = BufWriter::new(File::create(dir.join("index.txt"))?);
    vectors(&mut out, "VECTORS", &index.vectors)?;
    writeln!(out, "IVF {}", index.centers.len())?;
    for (center, list) in index.centers.iter().zip(&index.lists) {
        row(&mut out, center)?;
        ids(&mut out, list)?;
    }
    writeln!(out, "HNSW {}", index.graph.entry.expect("nonempty index"))?;
    for layers in &index.graph.links {
        writeln!(out, "{}", layers.len())?;
        for neighbors in layers {
            ids(&mut out, neighbors)?;
        }
    }
    out.flush()
}

fn code(out: &mut impl Write, code: RabitqCode) -> io::Result<()> {
    write!(out, " {} {} {}", code.signs, code.norm_squared, code.scale)
}

pub fn quantized(dir: &Path, codes: &Quantized) -> io::Result<()> {
    let mut out = BufWriter::new(File::create(dir.join("quantized.txt"))?);
    writeln!(out, "QUANTIZED_V1 {}\nPQ_BOOKS", codes.packed.len())?;
    for book in &codes.books {
        for word in book {
            row(&mut out, word)?;
        }
    }
    writeln!(out, "RABITQ_ROTATION")?;
    for v in &codes.rotation {
        row(&mut out, v)?;
    }
    writeln!(out, "MEAN")?;
    row(&mut out, &codes.mean)?;
    writeln!(out, "CODES")?;
    for (id, packed) in codes.packed.iter().enumerate() {
        write!(out, "{packed}")?;
        code(&mut out, codes.ivf[id])?;
        code(&mut out, codes.hnsw[id])?;
        writeln!(out)?;
    }
    out.flush()
}

pub fn queries_and_answers(
    dir: &Path,
    rows: &[Vector],
    queries: &[Vector],
    k: usize,
) -> io::Result<()> {
    let mut out = BufWriter::new(File::create(dir.join("queries.txt"))?);
    vectors(&mut out, "QUERIES", queries)?;
    out.flush()?;
    let mut answers = BufWriter::new(File::create(dir.join("knn_answers.txt"))?);
    writeln!(answers, "KNN_ANSWERS {} {k}", queries.len())?;
    for q in queries {
        let nearest: Vec<_> = knn(rows, q, k).into_iter().map(|h| h.id).collect();
        row(&mut answers, &nearest)?;
    }
    answers.flush()
}
