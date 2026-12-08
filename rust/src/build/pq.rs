use super::{kmeans, Rng};
use crate::{Books, Vector};

pub fn build(residuals: &[Vector]) -> (Books, Vec<u16>) {
    let mut rng = Rng::new(31);
    let mut books = [[[0.0; 2]; 16]; 4];
    let mut packed = vec![0; residuals.len()];
    for (block, book) in books.iter_mut().enumerate() {
        let rows: Vec<_> = residuals
            .iter()
            .map(|v| [v[2 * block], v[2 * block + 1]])
            .collect();
        let words = kmeans::train(&rows, 16, 6, &mut rng);
        book.copy_from_slice(&words);
        for (code, row) in packed.iter_mut().zip(&rows) {
            *code |= (kmeans::nearest(row, book) as u16) << (4 * block);
        }
    }
    (books, packed)
}
