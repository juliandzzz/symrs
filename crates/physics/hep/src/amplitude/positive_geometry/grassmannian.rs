//! Positive minors, Plücker quadrics and positroid cell certificates.

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::{RationalFunction, linear::matrix::RationalFunctionMatrix};

use super::PositiveGeometryError;

/// The oriented maximal minors of a full-rank rational matrix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrassmannianPoint {
    rank: usize,
    columns: usize,
    minors: BTreeMap<Vec<usize>, BigRational>,
}

impl GrassmannianPoint {
    pub fn from_matrix(rows: &[Vec<BigRational>]) -> Result<Self, PositiveGeometryError> {
        let rank = rows.len();
        let columns = rows.first().map_or(0, Vec::len);
        if rank == 0 || rank > columns || rows.iter().any(|r| r.len() != columns) {
            return Err(PositiveGeometryError::Parameters);
        }
        let mut minors = BTreeMap::new();
        for indices in subsets(columns, rank) {
            let entries = rows
                .iter()
                .flat_map(|r| {
                    indices
                        .iter()
                        .map(|&i| RationalFunction::from(r[i].clone()))
                })
                .collect();
            let matrix = RationalFunctionMatrix::new(rank, rank, entries)?;
            let determinant = matrix
                .determinant()?
                .as_rational()
                .expect("matrix entries are rational constants");
            minors.insert(indices, determinant);
        }
        if minors.values().all(Zero::is_zero) {
            return Err(PositiveGeometryError::Degenerate);
        }
        Ok(Self {
            rank,
            columns,
            minors,
        })
    }

    pub fn plucker_minor(&self, ordered_columns: &[usize]) -> Option<BigRational> {
        if ordered_columns.len() != self.rank || ordered_columns.iter().any(|&i| i >= self.columns)
        {
            return None;
        }
        let (sorted, sign) = oriented(ordered_columns);
        Some(match sign {
            -1 => -&self.minors[&sorted],
            0 => BigRational::zero(),
            _ => self.minors[&sorted].clone(),
        })
    }

    pub fn is_totally_positive(&self) -> bool {
        self.minors.values().all(Signed::is_positive)
    }

    pub fn positroid_cell(&self) -> Result<PositroidCell, PositiveGeometryError> {
        if self.minors.values().any(Signed::is_negative) {
            return Err(PositiveGeometryError::NotNonnegative);
        }
        let bases: BTreeSet<_> = self
            .minors
            .iter()
            .filter(|(_, c)| c.is_positive())
            .map(|(basis, _)| basis.clone())
            .collect();
        let necklace = grassmann_necklace(self.columns, &bases);
        let permutation = decorated_permutation(&necklace);
        Ok(PositroidCell {
            bases,
            necklace,
            permutation,
        })
    }
}

/// The image of an index, distinguishing the two kinds of decorated fixed points.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecoratedImage {
    Index(usize),
    Loop,
    Coloop,
}

/// Cell data in zero-based cyclic column order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PositroidCell {
    bases: BTreeSet<Vec<usize>>,
    necklace: Vec<Vec<usize>>,
    permutation: Vec<DecoratedImage>,
}

impl PositroidCell {
    pub fn grassmann_necklace(&self) -> &[Vec<usize>] {
        &self.necklace
    }

    pub fn decorated_permutation(&self) -> &[DecoratedImage] {
        &self.permutation
    }

    /// Positroid closure order is inclusion of the allowed nonzero bases.
    pub fn is_in_closure_of(&self, upper: &Self) -> bool {
        self.necklace.len() == upper.necklace.len() && self.bases.is_subset(&upper.bases)
    }

    /// Checks the weak-separation condition for proposed plabic face labels,
    /// including the boundary labels given by the Grassmann necklace.
    pub fn checks_plabic_labels(&self, labels: &[Vec<usize>]) -> bool {
        if labels.iter().any(|label| !self.bases.contains(label))
            || self.necklace.iter().any(|label| !labels.contains(label))
        {
            return false;
        }
        labels
            .iter()
            .enumerate()
            .all(|(i, a)| labels[i + 1..].iter().all(|b| weakly_separated(a, b)))
    }
}

/// An integral quadratic relation in signed products of ordered maximal minors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PluckerRelation(Vec<(i8, Vec<usize>, Vec<usize>)>);

impl PluckerRelation {
    pub fn terms(&self) -> &[(i8, Vec<usize>, Vec<usize>)] {
        &self.0
    }

    pub fn evaluate(&self, point: &GrassmannianPoint) -> Option<BigRational> {
        self.0
            .iter()
            .try_fold(BigRational::zero(), |sum, (sign, a, b)| {
                let product = point.plucker_minor(a)? * point.plucker_minor(b)?;
                Some(if *sign == 1 {
                    sum + product
                } else {
                    sum - product
                })
            })
    }
}

/// The quadratic generator family `Σ (-1)^j Δ_{I,J_j} Δ_{J minus J_j}`.
pub fn plucker_relations(rank: usize, columns: usize) -> Vec<PluckerRelation> {
    if rank == 0 || rank >= columns {
        return Vec::new();
    }
    let long = subsets(columns, rank + 1);
    let mut relations = Vec::new();
    for short in subsets(columns, rank - 1) {
        for large in &long {
            let terms: Vec<_> = large
                .iter()
                .enumerate()
                .filter(|(_, j)| !short.contains(j))
                .map(|(i, &j)| {
                    let mut a = short.clone();
                    let mut b = large.clone();
                    a.push(j);
                    b.remove(i);
                    (if i % 2 == 0 { 1 } else { -1 }, a, b)
                })
                .collect();
            if terms.len() >= 3 {
                relations.push(PluckerRelation(terms));
            }
        }
    }
    relations
}

/// The three-term subfamily sharing k−2 common indices. For general Gr(k,n)
/// use the full generator family when the entire Plücker ideal is needed.
pub fn three_term_plucker_relations(rank: usize, columns: usize) -> Vec<PluckerRelation> {
    plucker_relations(rank, columns)
        .into_iter()
        .filter(|r| r.0.len() == 3)
        .collect()
}

fn subsets(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut result = Vec::new();
    let mut current: Vec<_> = (0..k).collect();
    loop {
        result.push(current.clone());
        let Some(pivot) = (0..k).rfind(|&p| current[p] < n - k + p) else {
            break;
        };
        current[pivot] += 1;
        for i in pivot + 1..k {
            current[i] = current[i - 1] + 1;
        }
    }
    result
}

fn oriented(indices: &[usize]) -> (Vec<usize>, i8) {
    let inversions: usize = indices
        .iter()
        .enumerate()
        .map(|(i, &v)| indices[i + 1..].iter().filter(|&&w| w < v).count())
        .sum();
    let mut sorted = indices.to_vec();
    sorted.sort_unstable();
    let sign = if sorted.windows(2).any(|p| p[0] == p[1]) {
        0
    } else if inversions.is_multiple_of(2) {
        1
    } else {
        -1
    };
    (sorted, sign)
}

fn grassmann_necklace(n: usize, bases: &BTreeSet<Vec<usize>>) -> Vec<Vec<usize>> {
    (0..n)
        .map(|start| {
            bases
                .iter()
                .min_by_key(|basis| {
                    let split = basis.partition_point(|&i| i < start);
                    basis[split..]
                        .iter()
                        .chain(&basis[..split])
                        .map(|&i| if i < start { n - start + i } else { i - start })
                        .collect::<Vec<_>>()
                })
                .unwrap()
                .clone()
        })
        .collect()
}

fn decorated_permutation(necklace: &[Vec<usize>]) -> Vec<DecoratedImage> {
    necklace
        .iter()
        .enumerate()
        .map(|(i, here)| {
            let next = &necklace[(i + 1) % necklace.len()];
            if here == next {
                if here.contains(&i) {
                    DecoratedImage::Coloop
                } else {
                    DecoratedImage::Loop
                }
            } else {
                DecoratedImage::Index(*next.iter().find(|j| !here.contains(j)).unwrap())
            }
        })
        .collect()
}

fn weakly_separated(a: &[usize], b: &[usize]) -> bool {
    let mut diff: Vec<_> = a
        .iter()
        .filter(|x| !b.contains(x))
        .map(|&i| (i, false))
        .chain(b.iter().filter(|x| !a.contains(x)).map(|&i| (i, true)))
        .collect();
    diff.sort_unstable();
    diff.iter()
        .zip(diff.iter().cycle().skip(1))
        .filter(|(a, b)| a.1 != b.1)
        .count()
        <= 2
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vandermonde(rank: u32, values: &[i64]) -> GrassmannianPoint {
        let rows: Vec<_> = (0..rank)
            .map(|r| {
                values
                    .iter()
                    .map(|&x| BigRational::from_integer(x.pow(r).into()))
                    .collect()
            })
            .collect();
        GrassmannianPoint::from_matrix(&rows).unwrap()
    }

    #[test]
    fn positive_minors_and_quadrics_for_gr24_gr25_gr36() {
        for (k, n) in [(2, 4), (2, 5), (3, 6)] {
            let point = vandermonde(k as u32, &(0..n as i64).collect::<Vec<_>>());
            assert!(point.is_totally_positive());
            assert!(
                plucker_relations(k, n)
                    .iter()
                    .all(|r| r.evaluate(&point).unwrap().is_zero())
            );
            assert!(!three_term_plucker_relations(k, n).is_empty());
        }
    }

    #[test]
    fn boundary_cell_and_crossing_plabic_labels_are_distinguished() {
        let top = vandermonde(2, &[0, 1, 2, 3]).positroid_cell().unwrap();
        let lower = vandermonde(2, &[0, 1, 1, 2]).positroid_cell().unwrap();
        assert!(lower.is_in_closure_of(&top));
        assert!(!top.is_in_closure_of(&lower));
        assert_eq!(
            top.decorated_permutation(),
            &[2, 3, 0, 1].map(DecoratedImage::Index)
        );
        let mut labels = top.grassmann_necklace().to_vec();
        labels.push(vec![0, 2]);
        assert!(top.checks_plabic_labels(&labels));
        labels.push(vec![1, 3]);
        assert!(!top.checks_plabic_labels(&labels));
    }
}
