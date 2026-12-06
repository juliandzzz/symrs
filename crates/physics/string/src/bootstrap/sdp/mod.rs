//! Affine symmetric polynomial matrix programs on the real half-line.
//!
//! An exact Gram witness proves feasibility on all of `x >= 0`. Numerical
//! optimization searches a bounded Gram lift and does not certify feasibility,
//! infeasibility, or optimality of the original program.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use thiserror::Error;

mod numerical;

pub use numerical::{NumericalOptions, NumericalOutcome, NumericalSolution};

/// A polynomial with rational, symmetric matrix coefficients.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PolynomialMatrix {
    order: usize,
    coefficients: Vec<Vec<BigRational>>,
}

/// One constraint `P₀(x) + ∑ tᵢ Pᵢ(x) ⪰ 0` for all `x >= 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AffinePolynomialMatrix {
    constant: PolynomialMatrix,
    linear: Vec<PolynomialMatrix>,
    degree: usize,
    gram_orders: [usize; 2],
}

/// Maximize a rational linear objective in the affine parameters subject to
/// simultaneous positivity of all constraints on the half-line.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PolynomialMatrixProgram {
    objective: Vec<BigRational>,
    constraints: Vec<AffinePolynomialMatrix>,
}

/// The matrices `Q₀` and `Q₁` for `P(x) = V₀ᵀQ₀V₀ + x V₁ᵀQ₁V₁`.
/// Each `Vⱼ` is a vertical stack of `xᵏ I` in increasing monomial order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GramPair<T> {
    /// Dense row-major `Q₀`.
    pub unweighted: Vec<T>,
    /// Dense row-major `Q₁`; empty for a constant constraint.
    pub weighted: Vec<T>,
}

/// Invalid model, candidate witness, or numerical setup.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum PmpError {
    #[error("matrix order must be positive and its square must fit in usize")]
    MatrixOrder,
    #[error("coefficient of x^{power} must be a symmetric {order}×{order} row-major matrix")]
    CoefficientShape { power: usize, order: usize },
    #[error("rational inputs must have positive denominators")]
    InvalidRational,
    #[error("affine term {term} has a different matrix order than the constant term")]
    AffineOrder { term: usize },
    #[error("Gram matrix dimensions overflow usize")]
    GramOrder,
    #[error("constraint {constraint} has {actual} affine terms; expected {expected}")]
    AffineTerms {
        constraint: usize,
        actual: usize,
        expected: usize,
    },
    #[error("expected {expected} parameter values, got {actual}")]
    ParameterCount { expected: usize, actual: usize },
    #[error("expected {expected} Gram pairs, got {actual}")]
    GramPairCount { expected: usize, actual: usize },
    #[error(
        "constraint {constraint}, Q{block} must be a symmetric {order}×{order} row-major matrix"
    )]
    GramShape {
        constraint: usize,
        block: usize,
        order: usize,
    },
    #[error("constraint {constraint}, Q{block} is not positive semidefinite")]
    NotPositiveSemidefinite { constraint: usize, block: usize },
    #[error(
        "constraint {constraint} disagrees with the Gram witness at x^{power}, entry ({row}, {column})"
    )]
    CoefficientMismatch {
        constraint: usize,
        power: usize,
        row: usize,
        column: usize,
    },
    #[error("expected {expected} numerical parameter ranges, got {actual}")]
    RangeCount { expected: usize, actual: usize },
    #[error(
        "numerical parameter range {parameter} must be ordered with finite endpoints and finite width"
    )]
    ParameterRange { parameter: usize },
    #[error(
        "numerical tolerance, Gram bound, and cutting-plane round limit must be positive and within solver limits"
    )]
    NumericalOptions,
    #[error("rational input is outside the nonzero representable f64 range")]
    FloatConversion,
    #[error("the Gram lift exceeds the dense numerical solver limits")]
    NumericalSize,
}

impl PolynomialMatrix {
    /// Construct from row-major matrices, one per ascending power of `x`.
    /// An empty coefficient list represents zero.
    ///
    /// # Errors
    /// Rejects invalid dimensions, nonsymmetric coefficients, and invalid rationals.
    pub fn new(order: usize, mut coefficients: Vec<Vec<BigRational>>) -> Result<Self, PmpError> {
        if order == 0 || order.checked_mul(order).is_none() {
            return Err(PmpError::MatrixOrder);
        }
        for (power, matrix) in coefficients.iter().enumerate() {
            validate_rationals(matrix)?;
            if !has_symmetric_shape(matrix, order) {
                return Err(PmpError::CoefficientShape { power, order });
            }
        }
        while coefficients
            .last()
            .is_some_and(|matrix| matrix.iter().all(Zero::is_zero))
        {
            coefficients.pop();
        }
        Ok(Self {
            order,
            coefficients,
        })
    }

    fn coefficient(&self, entry: CoefficientEntry) -> Option<&BigRational> {
        self.coefficients
            .get(entry.power)
            .map(|matrix| &matrix[entry.row * self.order + entry.column])
    }
}

impl AffinePolynomialMatrix {
    /// Construct an affine constraint; `linear[i]` multiplies parameter `i`.
    ///
    /// # Errors
    /// Rejects inconsistent coefficient orders or overflowing Gram dimensions.
    pub fn new(
        constant: PolynomialMatrix,
        linear: Vec<PolynomialMatrix>,
    ) -> Result<Self, PmpError> {
        let mut degree = constant.coefficients.len().saturating_sub(1);
        for (term, matrix) in linear.iter().enumerate() {
            if matrix.order != constant.order {
                return Err(PmpError::AffineOrder { term });
            }
            degree = degree.max(matrix.coefficients.len().saturating_sub(1));
        }
        let gram_orders = [degree / 2 + 1, degree.div_ceil(2)].map(|monomials| {
            constant
                .order
                .checked_mul(monomials)
                .filter(|n| n.checked_mul(*n).is_some())
        });
        let [Some(q0), Some(q1)] = gram_orders else {
            return Err(PmpError::GramOrder);
        };
        Ok(Self {
            constant,
            linear,
            degree,
            gram_orders: [q0, q1],
        })
    }

    /// Orders of the unweighted and weighted Gram matrices, respectively.
    #[must_use]
    pub fn gram_orders(&self) -> [usize; 2] {
        self.gram_orders
    }

    fn diagonal_degree(&self, index: usize) -> Option<usize> {
        std::iter::once(&self.constant)
            .chain(&self.linear)
            .filter_map(|matrix| {
                let entry = index * matrix.order + index;
                matrix
                    .coefficients
                    .iter()
                    .rposition(|coefficient| !coefficient[entry].is_zero())
            })
            .max()
    }

    fn entries(&self) -> impl Iterator<Item = CoefficientEntry> {
        let order = self.constant.order;
        (0..=self.degree).flat_map(move |power| {
            (0..order).flat_map(move |row| {
                (row..order).map(move |column| CoefficientEntry { power, row, column })
            })
        })
    }
}

impl PolynomialMatrixProgram {
    /// Construct a program. Use a zero objective for feasibility only.
    /// The length of `objective` determines the number of parameters.
    ///
    /// # Errors
    /// Rejects invalid rationals and constraints with a mismatched parameter count.
    pub fn new(
        objective: Vec<BigRational>,
        constraints: Vec<AffinePolynomialMatrix>,
    ) -> Result<Self, PmpError> {
        validate_rationals(&objective)?;
        let expected = objective.len();
        for (constraint, matrix) in constraints.iter().enumerate() {
            let actual = matrix.linear.len();
            if actual != expected {
                return Err(PmpError::AffineTerms {
                    constraint,
                    actual,
                    expected,
                });
            }
        }
        Ok(Self {
            objective,
            constraints,
        })
    }

    /// Verify a rational witness and return its exact objective value.
    ///
    /// A successful verification proves feasibility only. The witness is not
    /// required to obey any numerical search bounds.
    ///
    /// # Errors
    /// Rejects malformed or non-PSD Gram matrices, invalid parameters, and
    /// any failure of the polynomial coefficient identities.
    pub fn verify(
        &self,
        parameters: &[BigRational],
        grams: &[GramPair<BigRational>],
    ) -> Result<BigRational, PmpError> {
        if parameters.len() != self.objective.len() {
            return Err(PmpError::ParameterCount {
                expected: self.objective.len(),
                actual: parameters.len(),
            });
        }
        if grams.len() != self.constraints.len() {
            return Err(PmpError::GramPairCount {
                expected: self.constraints.len(),
                actual: grams.len(),
            });
        }
        validate_rationals(parameters)?;
        for (index, (constraint, gram)) in self.constraints.iter().zip(grams).enumerate() {
            verify_constraint(index, constraint, parameters, gram)?;
        }
        Ok(self
            .objective
            .iter()
            .zip(parameters)
            .map(|(c, t)| c * t)
            .sum())
    }

    /// Search for a numerical optimum over box-bounded affine and Gram variables.
    ///
    /// Pass one closed interval `(lower, upper)` per parameter. A fixed parameter
    /// has equal endpoints. A PSD violation adds the necessary inequality
    /// `vᵀQv >= 0` using a numerically computed direction, not a sampled value of `x`.
    /// The box limits the search, not the exact program. The dense solver targets
    /// small, well-scaled instances; use [`Self::verify`] for rigorous feasibility.
    ///
    /// # Errors
    /// Rejects invalid ranges or options, an oversized dense lift, or rational
    /// inputs that overflow or underflow to zero in `f64`.
    pub fn solve_numerically(
        &self,
        ranges: &[(f64, f64)],
        options: NumericalOptions,
    ) -> Result<NumericalOutcome, PmpError> {
        numerical::solve(&self.objective, &self.constraints, ranges, options)
    }
}

fn verify_constraint(
    index: usize,
    constraint: &AffinePolynomialMatrix,
    parameters: &[BigRational],
    gram: &GramPair<BigRational>,
) -> Result<(), PmpError> {
    let matrices = [&gram.unweighted, &gram.weighted];
    for (block, (&matrix, order)) in matrices.iter().zip(constraint.gram_orders).enumerate() {
        validate_rationals(matrix)?;
        if !has_symmetric_shape(matrix, order) {
            return Err(PmpError::GramShape {
                constraint: index,
                block,
                order,
            });
        }
    }
    for entry in constraint.entries() {
        let mut difference = constraint
            .constant
            .coefficient(entry)
            .cloned()
            .unwrap_or_else(BigRational::zero);
        for (term, parameter) in constraint.linear.iter().zip(parameters) {
            if let Some(coefficient) = term.coefficient(entry) {
                difference += coefficient * parameter;
            }
        }
        for (block, (&matrix, order)) in matrices.iter().zip(constraint.gram_orders).enumerate() {
            for (row, column) in entry.gram_entries(constraint.constant.order, order, block) {
                difference -= &matrix[row * order + column];
            }
        }
        if !difference.is_zero() {
            return Err(PmpError::CoefficientMismatch {
                constraint: index,
                power: entry.power,
                row: entry.row,
                column: entry.column,
            });
        }
    }
    for (block, (matrix, order)) in matrices.into_iter().zip(constraint.gram_orders).enumerate() {
        if !is_positive_semidefinite(matrix.to_vec(), order) {
            return Err(PmpError::NotPositiveSemidefinite {
                constraint: index,
                block,
            });
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct CoefficientEntry {
    power: usize,
    row: usize,
    column: usize,
}

impl CoefficientEntry {
    fn gram_entries(
        self,
        order: usize,
        gram_order: usize,
        shift: usize,
    ) -> impl Iterator<Item = (usize, usize)> {
        let monomials = gram_order / order;
        (0..monomials).filter_map(move |i| {
            let j = self.power.checked_sub(shift)?.checked_sub(i)?;
            (j < monomials).then(|| (i * order + self.row, j * order + self.column))
        })
    }
}

fn validate_rationals(values: &[BigRational]) -> Result<(), PmpError> {
    if values.iter().any(|value| !value.denom().is_positive()) {
        return Err(PmpError::InvalidRational);
    }
    Ok(())
}

fn has_symmetric_shape(matrix: &[BigRational], order: usize) -> bool {
    matrix.len() == order * order
        && (0..order)
            .all(|row| (0..row).all(|col| matrix[row * order + col] == matrix[col * order + row]))
}

fn is_positive_semidefinite(mut matrix: Vec<BigRational>, order: usize) -> bool {
    // A positive pivot reduces to its Schur complement. A zero pivot in a
    // PSD matrix requires a zero row by the 2×2 principal minor test.
    for k in 0..order {
        let pivot = matrix[k * order + k].clone();
        if pivot.is_negative() {
            return false;
        }
        if pivot.is_zero() {
            if (k + 1..order).any(|j| !matrix[k * order + j].is_zero()) {
                return false;
            }
            continue;
        }
        for i in k + 1..order {
            let factor = &matrix[k * order + i] / &pivot;
            for j in i..order {
                let delta = &factor * &matrix[k * order + j];
                matrix[i * order + j] -= delta;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests;
