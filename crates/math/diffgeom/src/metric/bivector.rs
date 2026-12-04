//! Coordinate bivector indexing and matrix contraction over unordered coordinate pairs.

use symrs::Expr;

use crate::GeometryError;
use crate::scalar::{is_zero, normalize};

pub(super) fn pair_product(
    left: &[Expr],
    right: &[Expr],
    n: usize,
) -> Result<Vec<Expr>, GeometryError> {
    (0..n)
        .flat_map(|i| {
            (0..n).map(move |j| {
                let terms = (0..n).filter_map(|k| {
                    let a = &left[i * n + k];
                    let b = &right[k * n + j];
                    (!is_zero(a) && !is_zero(b)).then(|| Expr::mul([a.clone(), b.clone()]))
                });
                normalize(Expr::add(terms))
            })
        })
        .collect()
}

pub(super) struct Pairs {
    coordinates: Vec<(usize, usize)>,
    dimension: usize,
}

impl Pairs {
    pub(super) fn new(dimension: usize) -> Self {
        let coordinates = (0..dimension)
            .flat_map(|a| (a + 1..dimension).map(move |b| (a, b)))
            .collect();
        Self {
            coordinates,
            dimension,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.coordinates.len()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.coordinates.iter()
    }

    pub(super) fn oriented(&self, a: usize, b: usize) -> Option<(usize, bool)> {
        if a == b {
            return None;
        }
        let (i, j) = ordered_pair(a, b);
        let prefix = i * (2 * self.dimension - i - 1) / 2;
        Some((prefix + j - i - 1, a > b))
    }
}

pub(super) fn ordered_pair(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}
