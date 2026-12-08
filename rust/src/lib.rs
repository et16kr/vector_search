pub mod build;
pub mod load_index;
pub mod search;

use std::cmp::Ordering;
use std::path::PathBuf;

pub type Vector = [f64; 8];
pub type Books = [[[f64; 2]; 16]; 4];
pub type Rotation = [Vector; 8];
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Default)]
pub struct Graph {
    pub entry: Option<usize>,
    pub links: Vec<Vec<Vec<usize>>>, // [벡터 ID][층] = 이웃 ID들
}

pub struct Index {
    pub vectors: Vec<Vector>,
    pub centers: Vec<Vector>,
    pub lists: Vec<Vec<usize>>,
    pub graph: Graph,
}

#[derive(Clone, Copy)]
pub struct RabitqCode {
    pub signs: u8,
    pub norm_squared: f64,
    pub scale: f64,
}

pub struct Quantized {
    pub books: Books,
    pub packed: Vec<u16>,
    pub rotation: Rotation,
    pub mean: Vector,
    pub ivf: Vec<RabitqCode>,
    pub hnsw: Vec<RabitqCode>,
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub distance: f64,
    pub id: usize,
}

// BinaryHeap과 최종 정렬에서 같은 순서(거리, ID)를 사용한다.
impl Ord for Hit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.id.cmp(&other.id))
    }
}
impl PartialOrd for Hit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Hit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Hit {}

pub fn squared_l2<const D: usize>(a: &[f64; D], b: &[f64; D]) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum()
}

pub fn residual(x: &Vector, center: &Vector) -> Vector {
    std::array::from_fn(|i| x[i] - center[i])
}

pub fn dot(a: &Vector, b: &Vector) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn rotate(rows: &Rotation, x: &Vector) -> Vector {
    std::array::from_fn(|i| dot(&rows[i], x))
}

pub fn data_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("VECTOR_DATA_DIR") {
        return dir.into();
    }
    let local = PathBuf::from("data");
    if local.is_dir() {
        local
    } else {
        PathBuf::from("../data")
    }
}
