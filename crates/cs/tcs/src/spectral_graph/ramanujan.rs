use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::UniPolynomial;

use super::{
    EXACT_MATRIX_FAILURE, WeightedGraph, checked_size, rational_matrix, require_graph_work,
    zero_square,
};
use crate::{TcsError, TcsLimits};

/// An exact characteristic-polynomial witness for the Ramanujan decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RamanujanCertificate {
    /// The monic characteristic polynomial of `A² − 4(d − 1)I` with the
    /// factors from the trivial adjacency eigenvalues removed.
    pub nontrivial_characteristic: UniPolynomial,
    pub is_ramanujan: bool,
}

impl WeightedGraph {
    /// Tests the Ramanujan bound `|λ| ≤ 2√(d − 1)` for every nontrivial
    /// adjacency eigenvalue of a connected, unit-weight `d`-regular graph.
    /// The eigenvalue `d` is trivial, as is `−d` when the graph is bipartite.
    /// Equality at the bound is allowed. Loops and parallel edges are supported,
    /// with loops counted twice in the degree.
    ///
    /// # Errors
    /// Returns an error for exceeded limits or if the graph is empty, disconnected,
    /// nonregular, has degree zero, or has non-unit weights.
    pub fn is_ramanujan(&self, limits: TcsLimits) -> Result<bool, TcsError> {
        let spectrum = self.ramanujan_matrix(limits, 0)?;
        let trivial_positives = if spectrum.trivial_eigenvalue.is_positive() {
            spectrum.trivial_multiplicity
        } else {
            0
        };
        Ok(positive_inertia(spectrum.shifted_square) == trivial_positives)
    }

    /// Computes the exact nontrivial characteristic polynomial and the Ramanujan decision.
    /// Unlike the inertia decision, this retains a witness for independent verification.
    ///
    /// # Errors
    /// Returns the same domain and resource errors as [`Self::is_ramanujan`],
    /// or an error if the known trivial factor does not divide exactly.
    pub fn ramanujan_certificate(
        &self,
        limits: TcsLimits,
    ) -> Result<RamanujanCertificate, TcsError> {
        let spectrum = self.ramanujan_polynomial_input(limits)?;
        let factor =
            UniPolynomial::from_coefficients([-spectrum.trivial_eigenvalue, BigRational::one()]);
        let mut polynomial = characteristic_polynomial(&spectrum.shifted_square);
        for _ in 0..spectrum.trivial_multiplicity {
            polynomial = polynomial
                .exact_quotient(&factor)
                .ok_or(EXACT_MATRIX_FAILURE)?;
        }
        Ok(RamanujanCertificate {
            is_ramanujan: nonpositive_real_roots(&polynomial),
            nontrivial_characteristic: polynomial,
        })
    }

    /// Verifies the polynomial by exact determinant evaluations and checks the
    /// decision, without rerunning the characteristic-polynomial recurrence.
    /// Invalid certificate data is rejected with `Ok(false)`.
    ///
    /// # Errors
    /// Returns the same domain and resource errors as [`Self::is_ramanujan`],
    /// or an error if exact determinant evaluation fails.
    pub fn verify_ramanujan_certificate(
        &self,
        certificate: &RamanujanCertificate,
        limits: TcsLimits,
    ) -> Result<bool, TcsError> {
        let spectrum = self.ramanujan_polynomial_input(limits)?;
        let degree = self.order - spectrum.trivial_multiplicity;
        let polynomial = &certificate.nontrivial_characteristic;
        if polynomial.degree() != Some(degree)
            || polynomial
                .coefficients()
                .iter()
                .any(|c| c.denom().is_zero())
            || !polynomial.leading_coefficient().is_some_and(One::is_one)
            || certificate.is_ramanujan != nonpositive_real_roots(polynomial)
        {
            return Ok(false);
        }
        // Both candidate and true deflated polynomials are monic of degree d, so
        // agreement at d points away from the deleted root proves equality.
        for offset in 1..=degree {
            let offset = BigRational::from_integer(offset.into());
            let point = &spectrum.trivial_eigenvalue + &offset;
            let factor = if spectrum.trivial_multiplicity == 2 {
                &offset * &offset
            } else {
                offset
            };
            if characteristic_value(&spectrum.shifted_square, &point)?
                != polynomial.evaluate(&point) * factor
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn ramanujan_polynomial_input(&self, limits: TcsLimits) -> Result<RamanujanMatrix, TcsError> {
        limits.require_states(checked_size(self.order.checked_add(1))?)?;
        self.ramanujan_matrix(limits, checked_size(self.order.checked_pow(4))?)
    }

    fn ramanujan_matrix(
        &self,
        limits: TcsLimits,
        extra_work: usize,
    ) -> Result<RamanujanMatrix, TcsError> {
        let n = self.order;
        if n == 0 {
            return Err(TcsError::Unsupported(
                "Ramanujan test requires nonempty graph",
            ));
        }
        let component_work = self.component_work(limits)?;
        self.require_square_matrix(n, limits)?;
        require_graph_work(
            limits,
            &[
                Some(component_work),
                n.checked_pow(2).and_then(|n| n.checked_mul(3)),
                n.checked_pow(3).and_then(|n| n.checked_mul(4)),
                Some(extra_work),
            ],
        )?;
        self.require_unit_weights()?;
        let degrees = self.build_degrees();
        let degree = &degrees[0];
        if degree.is_zero() || degrees.iter().any(|d| d != degree) {
            return Err(TcsError::Unsupported(
                "Ramanujan test requires positive regular degree",
            ));
        }
        let component = self.color_positive_component(0);
        if component.colors.iter().any(Option::is_none) {
            return Err(TcsError::Unsupported(
                "Ramanujan test requires connected graph",
            ));
        }
        let threshold = (degree - BigRational::one()) * BigRational::from_integer(4.into());
        // Squaring puts both tails in one exact sign test without adjoining a square root.
        Ok(RamanujanMatrix {
            shifted_square: shifted_symmetric_square(&self.build_adjacency(), &threshold),
            trivial_eigenvalue: degree * degree - threshold,
            trivial_multiplicity: 1 + usize::from(component.bipartite),
        })
    }
}

struct RamanujanMatrix {
    shifted_square: Vec<Vec<BigRational>>,
    trivial_eigenvalue: BigRational,
    trivial_multiplicity: usize,
}

fn characteristic_polynomial(matrix: &[Vec<BigRational>]) -> UniPolynomial {
    let n = matrix.len();
    let mut auxiliary = zero_square(n);
    for (i, row) in auxiliary.iter_mut().enumerate() {
        row[i] = BigRational::one();
    }
    let mut coefficients = vec![BigRational::zero(); n + 1];
    coefficients[n] = BigRational::one();
    // Faddeev–LeVerrier: multiplication and exact trace division at each degree.
    for k in 1..=n {
        let mut next = zero_square(n);
        for (row, entries) in matrix.iter().zip(&mut next) {
            for (factor, auxiliary_row) in row
                .iter()
                .zip(&auxiliary)
                .filter(|(factor, _)| !factor.is_zero())
            {
                for (entry, value) in entries.iter_mut().zip(auxiliary_row) {
                    *entry += factor * value;
                }
            }
        }
        let trace: BigRational = next.iter().enumerate().map(|(i, row)| &row[i]).sum();
        let coefficient = -trace / BigRational::from_integer(k.into());
        for (i, row) in next.iter_mut().enumerate() {
            row[i] += &coefficient;
        }
        coefficients[n - k] = coefficient;
        auxiliary = next;
    }
    UniPolynomial::from_coefficients(coefficients)
}

fn characteristic_value(
    matrix: &[Vec<BigRational>],
    point: &BigRational,
) -> Result<BigRational, TcsError> {
    let shifted = matrix
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .enumerate()
                .map(|(j, entry)| if i == j { point - entry } else { -entry })
                .collect()
        })
        .collect();
    rational_matrix(shifted)?
        .determinant()
        .map_err(|_| EXACT_MATRIX_FAILURE)?
        .as_rational()
        .ok_or(EXACT_MATRIX_FAILURE)
}

fn nonpositive_real_roots(polynomial: &UniPolynomial) -> bool {
    // A real-rooted monic polynomial has no positive root iff its coefficients are nonnegative.
    polynomial
        .coefficients()
        .iter()
        .all(|coefficient| !coefficient.is_negative())
}

fn shifted_symmetric_square(
    matrix: &[Vec<BigRational>],
    threshold: &BigRational,
) -> Vec<Vec<BigRational>> {
    let mut result = zero_square(matrix.len());
    for (i, row) in matrix.iter().enumerate() {
        for (j, column) in matrix.iter().enumerate().skip(i) {
            let dot: BigRational = row.iter().zip(column).map(|(a, b)| a * b).sum();
            if i == j {
                result[i][i] = dot - threshold;
            } else {
                result[j][i] = dot.clone();
                result[i][j] = dot;
            }
        }
    }
    result
}

fn positive_inertia(mut matrix: Vec<Vec<BigRational>>) -> usize {
    let n = matrix.len();
    let mut positives = 0;
    for k in 0..n {
        let pivot = if let Some(i) = (k..n).find(|&i| !matrix[i][i].is_zero()) {
            i
        } else {
            let Some((i, j)) = (k..n).find_map(|i| {
                (i + 1..n)
                    .find(|&j| !matrix[i][j].is_zero())
                    .map(|j| (i, j))
            }) else {
                break;
            };
            // If all diagonals vanish, replacing e_i by e_i + e_j creates the pivot 2a_ij.
            for row in &mut matrix[k..] {
                let addend = row[j].clone();
                row[i] += addend;
            }
            let (upper, lower) = matrix.split_at_mut(j);
            for (entry, addend) in upper[i][k..].iter_mut().zip(&lower[0][k..]) {
                *entry += addend;
            }
            i
        };
        matrix.swap(k, pivot);
        for row in &mut matrix[k..] {
            row.swap(k, pivot);
        }
        let (upper, lower) = matrix.split_at_mut(k + 1);
        let pivot_row = &upper[k];
        positives += usize::from(pivot_row[k].is_positive());
        // A Schur complement is a congruence, so the pivot contributes its sign only.
        for (row, factor) in lower.iter_mut().zip(&pivot_row[k + 1..]) {
            if !factor.is_zero() {
                let factor = factor / &pivot_row[k];
                for (entry, value) in row[k + 1..].iter_mut().zip(&pivot_row[k + 1..]) {
                    *entry -= &factor * value;
                }
            }
        }
    }
    positives
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inertia_accepts_zero_diagonal_pivots_and_zero_eigenvalues() {
        // The span of e₀ and e₂ has eigenvalues ±2; the remaining direction is null.
        let matrix = [[0, 0, -2], [0, 0, 0], [-2, 0, 0]]
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|n| BigRational::from_integer(n.into()))
                    .collect()
            })
            .collect();
        assert_eq!(positive_inertia(matrix), 1);
    }
}
