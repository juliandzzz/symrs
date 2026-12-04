use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{RationalFunction, RationalFunctionMatrix, UniPolynomial};
use symrs_core::Symbol;

use super::{EXACT_MATRIX_FAILURE, WeightedGraph, checked_size, require_graph_work};
use crate::{TcsError, TcsLimits};

impl WeightedGraph {
    /// Nonbacktracking matrix `B[arc, next]` on two arcs per edge.
    /// Arc `2e` follows edge `e` as supplied, and arc `2e + 1` is its reverse.
    /// For loops these are distinct arcs; for parallel edges only the reverse
    /// arc of the same edge is forbidden.
    ///
    /// # Errors
    /// Returns an error for non-unit weights or if the matrix exceeds the limits.
    pub fn hashimoto_matrix(&self, limits: TcsLimits) -> Result<Vec<Vec<u8>>, TcsError> {
        let size = checked_size(self.edges.len().checked_mul(2))?;
        limits.require_states(size)?;
        limits.require_matrix(size, size)?;
        require_graph_work(limits, &[size.checked_pow(2), Some(size)])?;
        self.require_unit_weights()?;
        let arcs: Vec<_> = self
            .edges
            .iter()
            .flat_map(|&(u, v, _)| [(u, v), (v, u)])
            .collect();
        Ok(arcs
            .iter()
            .enumerate()
            .map(|(i, &(_, head))| {
                arcs.iter()
                    .enumerate()
                    .map(|(j, &(tail, _))| u8::from(head == tail && j != (i ^ 1)))
                    .collect()
            })
            .collect())
    }

    /// Reciprocal Ihara zeta polynomial `det(I − uB)` for a unit-weight graph.
    /// Uses the Ihara–Bass identity on the vertex matrix. If `m < n`, the
    /// factor `(1 − u²)^(n−m)` is divided out exactly, including for forests
    /// and graphs with isolated vertices.
    ///
    /// # Errors
    /// Returns an error for non-unit weights, exceeded limits, or failure of exact elimination.
    pub fn ihara_zeta_inverse(&self, limits: TcsLimits) -> Result<UniPolynomial, TcsError> {
        let n = self.order;
        let m = self.edges.len();
        if m == 0 {
            return Ok(UniPolynomial::one());
        }
        let determinant_degree = checked_size(n.checked_mul(2))?;
        let correction_power = m.abs_diff(n);
        let correction_terms = polynomial_length(correction_power)?;
        let output_terms = polynomial_length(m)?;
        let intermediate_terms = polynomial_length(determinant_degree)?;
        limits.require_states(intermediate_terms.max(correction_terms).max(output_terms))?;
        self.require_square_matrix(n, limits)?;
        require_graph_work(
            limits,
            &[
                n.checked_pow(3)
                    .and_then(|d| d.checked_mul(intermediate_terms.checked_pow(2)?)),
                correction_terms.checked_pow(2),
                correction_terms.checked_mul(intermediate_terms),
                Some(output_terms),
            ],
        )?;
        self.require_unit_weights()?;
        let determinant = self.bass_determinant(determinant_degree)?;
        match m.cmp(&n) {
            std::cmp::Ordering::Equal => Ok(determinant),
            std::cmp::Ordering::Greater => {
                Ok(determinant * bass_factor(correction_power, correction_terms))
            }
            std::cmp::Ordering::Less => determinant
                .exact_quotient(&bass_factor(correction_power, correction_terms))
                .ok_or(TcsError::Unsupported(
                    "Ihara–Bass factor did not divide exactly",
                )),
        }
    }

    fn bass_determinant(&self, maximum_degree: usize) -> Result<UniPolynomial, TcsError> {
        let variable = Symbol::new("u");
        let degrees = self.build_degrees();
        let rows = self
            .build_adjacency()
            .into_iter()
            .enumerate()
            .map(|(i, row)| {
                row.into_iter()
                    .enumerate()
                    .map(|(j, entry)| {
                        let coefficients = if i == j {
                            [BigRational::one(), -entry, &degrees[i] - BigRational::one()]
                        } else {
                            [BigRational::zero(), -entry, BigRational::zero()]
                        };
                        let polynomial =
                            UniPolynomial::from_coefficients(coefficients).to_polynomial(&variable);
                        RationalFunction::from_polynomial(polynomial)
                    })
                    .collect()
            })
            .collect();
        let determinant = RationalFunctionMatrix::from_rows(rows)
            .and_then(|matrix| matrix.determinant())
            .map_err(|_| EXACT_MATRIX_FAILURE)?;
        let polynomial = determinant
            .to_polynomial()
            .map_err(|_| EXACT_MATRIX_FAILURE)?;
        UniPolynomial::from_polynomial(&polynomial, &variable, maximum_degree)
            .map_err(|_| EXACT_MATRIX_FAILURE)
    }
}

fn polynomial_length(half_degree: usize) -> Result<usize, TcsError> {
    checked_size(
        half_degree
            .checked_mul(2)
            .and_then(|degree| degree.checked_add(1)),
    )
}

fn bass_factor(power: usize, terms: usize) -> UniPolynomial {
    let mut coefficients = vec![BigRational::zero(); terms];
    let mut binomial = BigInt::one();
    for j in 0..=power {
        let signed = if j % 2 == 0 {
            binomial.clone()
        } else {
            -&binomial
        };
        coefficients[2 * j] = BigRational::from_integer(signed);
        if j != power {
            binomial *= BigInt::from(power - j);
            binomial /= BigInt::from(j + 1);
        }
    }
    UniPolynomial::from_coefficients(coefficients)
}
