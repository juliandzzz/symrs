//! Exact finite entropic transport and two-endpoint Schrödinger scaling.
//!
//! For a strictly positive reference matrix `K`, minimize the generalized KL
//! divergence `KL(P || K) = sum(P_ij log(P_ij/K_ij) - P_ij + K_ij)` over
//! nonnegative couplings `P` with prescribed row and column marginals.
//! Logarithms are natural, with `0 log(0/k) = 0`. The reference need not
//! have unit mass or have the same total mass as the marginals.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::SymbolicMatrixError;
use symrs::{Expr, SymbolicExprMatrix, ln};
use thiserror::Error;

/// A positive rational reference and positive rational marginals of equal mass.
///
/// Rational inputs need not have rational optimal factors. This API computes
/// rational iterates and verifies rational witnesses; it does not solve for
/// exact nonrational factors.
#[derive(Debug)]
pub struct EntropicTransport {
    reference: Vec<Vec<BigRational>>,
    rows: Vec<BigRational>,
    columns: Vec<BigRational>,
}

/// Positive rational diagonal factors `(u, v)` defining `Q_ij = u_i K_ij v_j`.
///
/// A scaling is not necessarily a feasible coupling.
#[derive(Debug)]
pub struct TransportScaling<'a> {
    problem: &'a EntropicTransport,
    row_scales: Vec<BigRational>,
    column_scales: Vec<BigRational>,
}

/// Exact signed discrepancies between the scaled and prescribed marginals.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MarginalResiduals {
    rows: Vec<BigRational>,
    columns: Vec<BigRational>,
}

/// An invalid transport problem or an invalid/infeasible scaling witness.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum EntropicTransportError {
    #[error("reference must be a nonempty rectangle of the marginal dimensions")]
    ReferenceShape,
    #[error("reference entry ({row}, {column}) must be a strictly positive rational")]
    ReferenceEntry { row: usize, column: usize },
    #[error("{vector} entry {index} must be a strictly positive rational")]
    VectorEntry { vector: &'static str, index: usize },
    #[error("row and column marginals must have equal total mass")]
    UnequalMass,
    #[error("scaling vectors must match the row and column dimensions")]
    ScaleShape,
    #[error("scaled reference does not have the prescribed marginals")]
    NonzeroResiduals(MarginalResiduals),
}

impl EntropicTransport {
    /// Constructs a finite positive transport problem.
    ///
    /// # Errors
    /// Rejects empty or mismatched dimensions, invalid or nonpositive rationals,
    /// and unequal total marginal masses.
    pub fn new(
        reference: Vec<Vec<BigRational>>,
        rows: Vec<BigRational>,
        columns: Vec<BigRational>,
    ) -> Result<Self, EntropicTransportError> {
        if rows.is_empty()
            || columns.is_empty()
            || reference.len() != rows.len()
            || reference.iter().any(|row| row.len() != columns.len())
        {
            return Err(EntropicTransportError::ReferenceShape);
        }
        let reference = reference
            .into_iter()
            .enumerate()
            .map(|(row, entries)| {
                entries
                    .into_iter()
                    .enumerate()
                    .map(|(column, value)| {
                        positive_rational(value)
                            .ok_or(EntropicTransportError::ReferenceEntry { row, column })
                    })
                    .collect::<Result<_, _>>()
            })
            .collect::<Result<_, _>>()?;
        let rows = positive_vector(rows, "row marginal")?;
        let columns = positive_vector(columns, "column marginal")?;
        if rows.iter().sum::<BigRational>() != columns.iter().sum::<BigRational>() {
            return Err(EntropicTransportError::UnequalMass);
        }
        Ok(Self {
            reference,
            rows,
            columns,
        })
    }

    /// Checks the dimensions and strict positivity of user-supplied factors.
    ///
    /// # Errors
    /// Rejects a dimension mismatch or an invalid or nonpositive rational.
    pub fn scaling(
        &self,
        row_scales: Vec<BigRational>,
        column_scales: Vec<BigRational>,
    ) -> Result<TransportScaling<'_>, EntropicTransportError> {
        if row_scales.len() != self.rows.len() || column_scales.len() != self.columns.len() {
            return Err(EntropicTransportError::ScaleShape);
        }
        Ok(TransportScaling {
            problem: self,
            row_scales: positive_vector(row_scales, "row scale")?,
            column_scales: positive_vector(column_scales, "column scale")?,
        })
    }

    /// Performs exactly `sweeps` row-then-column Sinkhorn sweeps from unit factors.
    ///
    /// Zero sweeps return the reference scaling. After any nonzero number of
    /// sweeps the column residual is zero, but the row residual need not be.
    /// This is not a convergence test. Rational numerators and denominators
    /// can grow with the number of sweeps.
    pub fn sinkhorn(&self, sweeps: usize) -> TransportScaling<'_> {
        let mut row_scales = vec![BigRational::one(); self.rows.len()];
        let mut column_scales = vec![BigRational::one(); self.columns.len()];
        for _ in 0..sweeps {
            for ((scale, target), row) in row_scales.iter_mut().zip(&self.rows).zip(&self.reference)
            {
                *scale = target / row_dot(row, &column_scales);
            }
            for (column, (scale, target)) in column_scales.iter_mut().zip(&self.columns).enumerate()
            {
                *scale = target / column_dot(&self.reference, column, &row_scales);
            }
        }
        TransportScaling {
            problem: self,
            row_scales,
            column_scales,
        }
    }
}

impl TransportScaling<'_> {
    /// Returns the row and column diagonal factors, respectively.
    pub fn scales(&self) -> (&[BigRational], &[BigRational]) {
        (&self.row_scales, &self.column_scales)
    }

    /// Materializes the scaled matrix `Q` as exact rational expressions.
    ///
    /// # Errors
    /// Returns the symbolic matrix constructor's resource-limit errors.
    pub fn coupling(&self) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
        let entries =
            self.problem
                .reference
                .iter()
                .zip(&self.row_scales)
                .enumerate()
                .flat_map(|(row, (entries, u))| {
                    entries.iter().zip(&self.column_scales).enumerate().map(
                        move |(column, (k, v))| {
                            (row, column, Expr::from_normalized_rational((u * k) * v))
                        },
                    )
                });
        SymbolicExprMatrix::from_triplets(self.row_scales.len(), self.column_scales.len(), entries)
    }

    /// Returns the scaled row and column sums minus the prescribed marginals.
    pub fn marginal_residuals(&self) -> MarginalResiduals {
        MarginalResiduals {
            rows: self
                .row_masses()
                .zip(&self.problem.rows)
                .map(|(sum, target)| sum - target)
                .collect(),
            columns: self
                .column_scales
                .iter()
                .zip(&self.problem.columns)
                .enumerate()
                .map(|(column, (v, target))| {
                    v * column_dot(&self.problem.reference, column, &self.row_scales) - target
                })
                .collect(),
        }
    }

    /// Returns the exact concave dual lower bound, even for an infeasible `Q`.
    ///
    /// In additive potentials `log(u)` and `log(v)` it is
    /// `D = dot(a, log(u)) + dot(b, log(v)) + sum(K - Q)` for marginals `a, b`.
    pub fn dual_objective(&self) -> Expr {
        self.dual_at_mass(self.row_masses().sum())
    }

    /// Certifies that `Q` is the unique optimal coupling and returns its exact KL value.
    ///
    /// For every feasible real `P`, expanding `log(Q_ij/K_ij) = log(u_i) + log(v_j)`
    /// gives `KL(P || K) - D = KL(P || Q)`. Each summand of `KL(P || Q)` is
    /// nonnegative and vanishes only at `P_ij = Q_ij`, including the zero-mass
    /// boundary convention. Thus checking both marginals of `Q` gives a zero-gap
    /// certificate without comparing symbolic logarithms. The coupling is unique,
    /// although reciprocal rescaling of the two factors leaves it unchanged.
    ///
    /// # Errors
    /// Returns the exact signed residuals if either marginal is incorrect.
    pub fn certify_optimality(&self) -> Result<Expr, EntropicTransportError> {
        let residuals = self.marginal_residuals();
        if !residuals.is_zero() {
            return Err(EntropicTransportError::NonzeroResiduals(residuals));
        }
        Ok(self.dual_at_mass(self.problem.rows.iter().sum()))
    }

    fn row_masses(&self) -> impl Iterator<Item = BigRational> + '_ {
        self.problem
            .reference
            .iter()
            .zip(&self.row_scales)
            .map(|(row, u)| u * row_dot(row, &self.column_scales))
    }

    fn dual_at_mass(&self, scaled_mass: BigRational) -> Expr {
        let reference_mass: BigRational = self.problem.reference.iter().flatten().sum();
        let terms = weighted_logs(&self.problem.rows, &self.row_scales)
            .chain(weighted_logs(&self.problem.columns, &self.column_scales))
            .chain([Expr::from_normalized_rational(reference_mass - scaled_mass)]);
        Expr::add(terms)
    }
}

impl MarginalResiduals {
    /// Returns the signed row residuals.
    pub fn rows(&self) -> &[BigRational] {
        &self.rows
    }

    /// Returns the signed column residuals.
    pub fn columns(&self) -> &[BigRational] {
        &self.columns
    }

    /// Tests whether both marginal constraints hold exactly.
    pub fn is_zero(&self) -> bool {
        self.rows.iter().chain(&self.columns).all(Zero::is_zero)
    }
}

fn positive_rational(value: BigRational) -> Option<BigRational> {
    let (numerator, denominator) = value.into_raw();
    if denominator.is_zero() {
        return None;
    }
    let value = BigRational::new(numerator, denominator);
    value.is_positive().then_some(value)
}

fn positive_vector(
    values: Vec<BigRational>,
    vector: &'static str,
) -> Result<Vec<BigRational>, EntropicTransportError> {
    values
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            positive_rational(value).ok_or(EntropicTransportError::VectorEntry { vector, index })
        })
        .collect()
}

fn row_dot(row: &[BigRational], column_scales: &[BigRational]) -> BigRational {
    row.iter().zip(column_scales).map(|(k, v)| k * v).sum()
}

fn column_dot(
    reference: &[Vec<BigRational>],
    column: usize,
    row_scales: &[BigRational],
) -> BigRational {
    reference
        .iter()
        .zip(row_scales)
        .map(|(row, u)| &row[column] * u)
        .sum()
}

fn weighted_logs<'a>(
    weights: &'a [BigRational],
    factors: &'a [BigRational],
) -> impl Iterator<Item = Expr> + 'a {
    weights
        .iter()
        .zip(factors)
        .filter(|(_, factor)| !factor.is_one())
        .map(|(weight, factor)| {
            Expr::mul([
                Expr::from_normalized_rational(weight.clone()),
                ln(Expr::from_normalized_rational(factor.clone())),
            ])
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_rational_scaling_certifies_nonuniform_rectangular_transport() {
        let problem = nonuniform_problem();
        let scaling = problem
            .scaling(vec![r(1, 2), r(1, 1)], ints([2, 1, 1]))
            .unwrap();

        let residuals = scaling.marginal_residuals();
        assert_eq!(residuals.rows(), ints([0, 0]));
        assert_eq!(residuals.columns(), ints([0, 0, 0]));
        let coupling = scaling.coupling().unwrap();
        assert_eq!(coupling.shape(), (2, 3));
        for (i, row) in [[1, 1, 2], [4, 1, 1]].into_iter().enumerate() {
            for (j, value) in row.into_iter().enumerate() {
                assert_eq!(coupling.entry(i, j).unwrap(), Expr::integer(value));
            }
        }

        let expected = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(4), ln(Expr::rational(1, 2).unwrap())]),
            Expr::mul([Expr::integer(5), ln(Expr::integer(2))]),
        ]);
        assert_eq!(scaling.dual_objective(), expected);
        assert_eq!(scaling.certify_optimality().unwrap(), expected);
    }

    #[test]
    fn finite_sweeps_return_exact_residuals_not_a_convergence_claim() {
        let problem = nonuniform_problem();
        let initial = problem.sinkhorn(0);
        assert_eq!(
            initial.scales(),
            (ints([1, 1]).as_slice(), ints([1, 1, 1]).as_slice())
        );
        assert_eq!(initial.marginal_residuals().rows(), ints([3, -2]));
        assert_eq!(initial.marginal_residuals().columns(), ints([-2, 1, 2]));
        assert_eq!(initial.dual_objective(), Expr::integer(0));

        let after_one = problem.sinkhorn(1);
        assert_eq!(
            after_one.scales(),
            (
                [r(4, 7), r(3, 2)].as_slice(),
                [r(7, 5), r(28, 37), r(42, 53)].as_slice()
            )
        );
        let residuals = after_one.marginal_residuals();
        assert_eq!(residuals.rows(), &[r(-5136, 9805), r(5136, 9805)]);
        assert_eq!(residuals.columns(), ints([0, 0, 0]));
        assert_eq!(
            after_one.certify_optimality(),
            Err(EntropicTransportError::NonzeroResiduals(residuals))
        );
    }

    #[test]
    fn zero_row_residual_does_not_certify_an_incorrect_column_marginal() {
        let problem = nonuniform_problem();
        let row_only = problem
            .scaling(vec![r(4, 7), r(3, 2)], ints([1, 1, 1]))
            .unwrap();
        let residuals = row_only.marginal_residuals();
        assert_eq!(residuals.rows(), ints([0, 0]));
        assert_eq!(residuals.columns(), &[r(-10, 7), r(9, 14), r(11, 14)]);
        assert_eq!(
            row_only.certify_optimality(),
            Err(EntropicTransportError::NonzeroResiduals(residuals))
        );
    }

    #[test]
    fn exact_finite_hit_matches_the_direct_generalized_kl_value() {
        let problem = EntropicTransport::new(
            vec![vec![r(1, 6), r(1, 3)]],
            ints([1]),
            vec![r(1, 3), r(2, 3)],
        )
        .unwrap();
        let scaling = problem.sinkhorn(1);
        assert!(scaling.marginal_residuals().is_zero());
        // The primal plan (1/3, 2/3) has ratios (2, 2) and mass correction 1/2 - 1.
        let log_two = ln(Expr::integer(2));
        let expected = Expr::add([
            Expr::mul([Expr::rational(1, 3).unwrap(), log_two.clone()]),
            Expr::mul([Expr::rational(2, 3).unwrap(), log_two]),
            Expr::rational(-1, 2).unwrap(),
        ]);
        assert_eq!(scaling.certify_optimality().unwrap(), expected);
    }

    #[test]
    fn dual_uses_the_scaled_mass_even_when_the_scaling_is_infeasible() {
        let problem = nonuniform_problem();
        let scaling = problem.scaling(ints([2, 2]), ints([1, 1, 1])).unwrap();
        assert_eq!(
            scaling.dual_objective(),
            Expr::add([
                Expr::integer(-11),
                Expr::mul([Expr::integer(10), ln(Expr::integer(2))]),
            ]),
        );
    }

    #[test]
    fn constructor_rejects_bad_shapes_entries_and_mass() {
        assert_eq!(
            EntropicTransport::new(vec![], vec![], vec![]).unwrap_err(),
            EntropicTransportError::ReferenceShape
        );
        assert_eq!(
            EntropicTransport::new(vec![ints([1, 2]), ints([3])], ints([1, 1]), ints([1, 1]))
                .unwrap_err(),
            EntropicTransportError::ReferenceShape
        );
        assert_eq!(
            EntropicTransport::new(vec![ints([0])], ints([1]), ints([1])).unwrap_err(),
            EntropicTransportError::ReferenceEntry { row: 0, column: 0 }
        );
        let invalid = BigRational::new_raw(1.into(), 0.into());
        assert_eq!(
            EntropicTransport::new(vec![ints([1])], vec![invalid], ints([1])).unwrap_err(),
            EntropicTransportError::VectorEntry {
                vector: "row marginal",
                index: 0
            }
        );
        assert_eq!(
            EntropicTransport::new(vec![ints([1])], ints([1]), ints([-1])).unwrap_err(),
            EntropicTransportError::VectorEntry {
                vector: "column marginal",
                index: 0
            }
        );
        assert_eq!(
            EntropicTransport::new(vec![ints([1])], ints([1]), ints([2])).unwrap_err(),
            EntropicTransportError::UnequalMass
        );
    }

    #[test]
    fn scaling_requires_two_positive_vectors_and_normalizes_raw_ratios() {
        let problem = nonuniform_problem();
        assert_eq!(
            problem.scaling(ints([1]), ints([2, 1, 1])).unwrap_err(),
            EntropicTransportError::ScaleShape
        );
        assert_eq!(
            problem.scaling(ints([0, 1]), ints([2, 1, 1])).unwrap_err(),
            EntropicTransportError::VectorEntry {
                vector: "row scale",
                index: 0
            }
        );
        assert_eq!(
            problem.scaling(ints([1, 1]), ints([2, -1, 1])).unwrap_err(),
            EntropicTransportError::VectorEntry {
                vector: "column scale",
                index: 1
            }
        );
        let raw_half = BigRational::new_raw((-2).into(), (-4).into());
        let scaling = problem
            .scaling(vec![raw_half, r(1, 1)], ints([2, 1, 1]))
            .unwrap();
        assert_eq!(scaling.scales().0[0].denom(), &2.into());
        assert!(scaling.certify_optimality().is_ok());
    }

    fn nonuniform_problem() -> EntropicTransport {
        EntropicTransport::new(
            vec![ints([1, 2, 4]), ints([2, 1, 1])],
            ints([4, 6]),
            ints([5, 2, 3]),
        )
        .unwrap()
    }

    fn r(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn ints(values: impl IntoIterator<Item = i64>) -> Vec<BigRational> {
        values.into_iter().map(|value| r(value, 1)).collect()
    }
}
