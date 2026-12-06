//! Exact Gram–Schmidt data and the local updates used by LLL.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

/// The exact Gram–Schmidt decomposition of an independent integer row basis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GramSchmidt {
    orthogonal_rows: Vec<Vec<BigRational>>,
    coefficients: Vec<Vec<BigRational>>,
    squared_norms: Vec<BigRational>,
}

impl GramSchmidt {
    /// The non-normalized, mutually orthogonal rows `b*_i`.
    pub fn orthogonal_rows(&self) -> &[Vec<BigRational>] {
        &self.orthogonal_rows
    }

    /// Row `i` contains `mu[i][j]` for `0 <= j < i`, with unit diagonal implicit:
    /// `b_i = b*_i + sum_{j<i} mu[i][j] b*_j`.
    pub fn coefficients(&self) -> &[Vec<BigRational>] {
        &self.coefficients
    }

    /// Squared Euclidean norms of the orthogonal rows, all strictly positive.
    pub fn squared_norms(&self) -> &[BigRational] {
        &self.squared_norms
    }

    pub(super) fn compute(rows: &[Vec<BigInt>]) -> Result<Self, usize> {
        let mut gso = Self {
            orthogonal_rows: Vec::with_capacity(rows.len()),
            coefficients: Vec::with_capacity(rows.len()),
            squared_norms: Vec::with_capacity(rows.len()),
        };
        // Bareiss elimination on the Gram matrix augmented by the row coordinates.
        // After j projections the integral residual is scaled by the j-row Gram determinant.
        let mut determinants = Vec::with_capacity(rows.len() + 1);
        determinants.push(BigInt::one());
        let mut scaled_rows: Vec<Vec<BigInt>> = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let mut residual = row.clone();
            let mut coefficients = Vec::with_capacity(i);
            for (j, previous) in scaled_rows.iter().enumerate() {
                let cross = integer_dot(&residual, &rows[j]);
                let pivot = &determinants[j + 1];
                let preceding = &determinants[j];
                for (entry, direction) in residual.iter_mut().zip(previous) {
                    *entry = (&*entry * pivot - &cross * direction) / preceding;
                }
                coefficients.push(BigRational::new(cross, pivot.clone()));
            }
            let determinant = integer_dot(&residual, row);
            if determinant.is_zero() {
                return Err(i);
            }
            let denominator = &determinants[i];
            let orthogonal = residual
                .iter()
                .map(|entry| BigRational::new(entry.clone(), denominator.clone()))
                .collect();
            gso.orthogonal_rows.push(orthogonal);
            gso.coefficients.push(coefficients);
            gso.squared_norms
                .push(BigRational::new(determinant.clone(), denominator.clone()));
            scaled_rows.push(residual);
            determinants.push(determinant);
        }
        Ok(gso)
    }

    pub(super) fn is_lll_reduced(&self, delta: &BigRational) -> bool {
        (1..self.squared_norms.len()).all(|i| self.is_lll_row_reduced(i, delta))
    }

    pub(super) fn is_lll_row_reduced(&self, row: usize, delta: &BigRational) -> bool {
        self.coefficients[row].iter().all(at_most_half) && self.satisfies_lovasz(row, delta)
    }

    pub(super) fn size_reduction_factor(&self, row: usize, source: usize) -> Option<BigInt> {
        let mu = &self.coefficients[row][source];
        (!at_most_half(mu)).then(|| nearest_integer(mu))
    }

    pub(super) fn satisfies_lovasz(&self, right: usize, delta: &BigRational) -> bool {
        let left = right - 1;
        let mu = &self.coefficients[right][left];
        self.squared_norms[right] >= (delta - mu * mu) * &self.squared_norms[left]
    }

    pub(super) fn add_scaled_row(&mut self, target: usize, source: usize, scale: &BigInt) {
        let scale = BigRational::from_integer(scale.clone());
        let (prefix, suffix) = self.coefficients.split_at_mut(target);
        let target = &mut suffix[0];
        for (entry, coefficient) in target.iter_mut().zip(&prefix[source]) {
            *entry += &scale * coefficient;
        }
        target[source] += scale;
    }

    pub(super) fn swap_adjacent_rows(&mut self, right: usize) {
        let left = right - 1;
        let mu = self.coefficients[right][left].clone();
        let left_norm = &self.squared_norms[left];
        let right_norm = &self.squared_norms[right];
        let weighted_mu = &mu * left_norm;
        let new_left_norm = right_norm + &mu * &weighted_mu;
        let new_mu = weighted_mu / &new_left_norm;
        self.squared_norms[right] = left_norm * right_norm / &new_left_norm;
        self.squared_norms[left] = new_left_norm;

        let (prefix, suffix) = self.orthogonal_rows.split_at_mut(right);
        for (l, r) in prefix[left].iter_mut().zip(&mut suffix[0]) {
            // The new left vector is the old right row with its earlier projections removed.
            let new_left = &*r + &mu * &*l;
            *r = &*l - &new_mu * &new_left;
            *l = new_left;
        }

        let (prefix, suffix) = self.coefficients.split_at_mut(right);
        prefix[left].swap_with_slice(&mut suffix[0][..left]);
        suffix[0][left] = new_mu.clone();
        for row in &mut suffix[1..] {
            // Re-express the same component in the new pair of orthogonal rows.
            let new_right = &row[left] - &mu * &row[right];
            row[left] = &row[right] + &new_mu * &new_right;
            row[right] = new_right;
        }
    }

    pub(super) fn project_target(&self, target: &[BigRational]) -> Vec<BigRational> {
        self.orthogonal_rows
            .iter()
            .zip(&self.squared_norms)
            .map(|(row, norm)| dot(target, row) / norm)
            .collect()
    }

    pub(super) fn nearest_plane_coefficients(&self, target: &[BigRational]) -> Vec<BigInt> {
        let mut coefficients = vec![BigInt::zero(); target.len()];
        for i in (0..target.len()).rev() {
            let center = &target[i] - self.higher_row_contribution(i, &coefficients[i + 1..]);
            coefficients[i] = nearest_integer(&center);
        }
        coefficients
    }

    pub(super) fn projected_distance(
        &self,
        target: &[BigRational],
        coefficients: &[BigInt],
    ) -> BigRational {
        target
            .iter()
            .enumerate()
            .map(|(i, coordinate)| {
                let offset = BigRational::from_integer(coefficients[i].clone())
                    + self.higher_row_contribution(i, &coefficients[i + 1..])
                    - coordinate;
                self.projected_contribution(i, &offset)
            })
            .sum()
    }

    pub(super) fn projected_contribution(&self, level: usize, offset: &BigRational) -> BigRational {
        offset * offset * &self.squared_norms[level]
    }

    pub(super) fn higher_row_contribution(&self, level: usize, higher: &[BigInt]) -> BigRational {
        self.coefficients[level + 1..][..higher.len()]
            .iter()
            .zip(higher)
            .filter(|(_, c)| !c.is_zero())
            .map(|(row, c)| &row[level] * BigRational::from_integer(c.clone()))
            .sum()
    }
}

pub(super) fn dot(left: &[BigRational], right: &[BigRational]) -> BigRational {
    assert_eq!(left.len(), right.len(), "dot-product dimensions agree");
    left.iter().zip(right).map(|(l, r)| l * r).sum()
}

pub(super) fn nearest_integer(value: &BigRational) -> BigInt {
    value.round().to_integer()
}

fn at_most_half(value: &BigRational) -> bool {
    (value.numer().abs() << 1) <= *value.denom()
}

fn integer_dot(left: &[BigInt], right: &[BigInt]) -> BigInt {
    left.iter().zip(right).map(|(l, r)| l * r).sum()
}
