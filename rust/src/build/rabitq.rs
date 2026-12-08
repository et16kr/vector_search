use super::Rng;
use crate::{dot, rotate, RabitqCode, Rotation, Vector};

pub fn rotation(rng: &mut Rng) -> Rotation {
    let mut basis = [[0.0; 8]; 8];
    for i in 0..basis.len() {
        loop {
            let mut row: Vector = std::array::from_fn(|_| rng.normal());
            for previous in &basis[..i] {
                let projection = dot(&row, previous);
                for (x, y) in row.iter_mut().zip(previous) {
                    *x -= projection * y;
                }
            }
            let length = dot(&row, &row).sqrt();
            if length > 1e-10 {
                basis[i] = row.map(|x| x / length);
                break;
            }
        }
    }
    basis
}

pub fn encode(rotation: &Rotation, residual: &Vector) -> RabitqCode {
    let rotated = rotate(rotation, residual);
    let norm_squared = dot(&rotated, &rotated);
    let l1: f64 = rotated.iter().map(|x| x.abs()).sum();
    let mut signs = 0;
    for (d, &x) in rotated.iter().enumerate() {
        if x >= 0.0 {
            signs |= 1 << d;
        }
    }
    RabitqCode {
        signs,
        norm_squared,
        scale: if l1 == 0.0 { 0.0 } else { norm_squared / l1 },
    }
}
