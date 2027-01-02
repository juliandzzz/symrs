//! Exact rational witness search for small matrices using semialgebraic constraints.

mod parameterization;
mod predicate;

use std::collections::BTreeMap;
use std::fmt;

use num_rational::BigRational;
use num_traits::Zero;
use symrs::math::{FactorizationError, RationalFunctionError, SymbolicMatrixError};
use symrs::{PolynomialError, Symbol, SymbolicExprMatrix, real_geometry::GeometryError};
use symrs_verify::smt::{ModelError, RelationOp, SmtFormula, SmtLimits, SmtResult, SmtUnknown};
use thiserror::Error;

use parameterization::{Parameterization, RationalCoordinates};
use predicate::Predicate;

/// A constraint on a matrix of total rational polynomials.
#[derive(Clone, Debug)]
pub struct MatrixWitnessConstraint {
    matrix: SymbolicExprMatrix,
    predicate: Predicate,
}

impl MatrixWitnessConstraint {
    /// Require exactly `rank` linearly independent rows or columns.
    #[must_use]
    pub fn rank(matrix: SymbolicExprMatrix, rank: usize) -> Self {
        Self {
            matrix,
            predicate: Predicate::Rank(rank),
        }
    }

    /// Compare the determinant on the same distinct zero-based rows and columns.
    pub fn principal_minor(
        matrix: SymbolicExprMatrix,
        indices: Vec<usize>,
        relation: RelationOp,
        bound: BigRational,
    ) -> Result<Self, MatrixWitnessError> {
        Ok(Self {
            matrix,
            predicate: Predicate::PrincipalMinor {
                indices,
                relation,
                bound: normalize_bound(bound)?,
            },
        })
    }

    /// Compare the operator norm (largest singular value) with an exact rational bound.
    pub fn op_norm(
        matrix: SymbolicExprMatrix,
        relation: RelationOp,
        bound: BigRational,
    ) -> Result<Self, MatrixWitnessError> {
        Ok(Self {
            matrix,
            predicate: Predicate::OperatorNorm {
                relation,
                bound: normalize_bound(bound)?,
            },
        })
    }
}

impl fmt::Display for MatrixWitnessConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} for a {}×{} matrix",
            self.predicate,
            self.matrix.rows(),
            self.matrix.columns()
        )
    }
}

/// Invalid input or an unsuccessful rational witness extraction.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MatrixWitnessError {
    #[error("at least one named witness matrix is required")]
    EmptyMatrices,
    #[error("matrix witness dimensions must be in 1..=4, got {0}×{1}")]
    Shape(usize, usize),
    #[error("a principal minor requires a square matrix and distinct in-range indices")]
    PrincipalMinorIndices,
    #[error("matrix witness bound has zero denominator")]
    InvalidBound,
    #[error("matrix witness entries exceed the polynomial parameterization budget")]
    EntryBudget,
    #[error("could not certify CAD sample coordinate `{0}` as rational")]
    NonRationalSample(Symbol),
    #[error("the extracted candidate failed independent exact verification")]
    InvalidCandidate,
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
    #[error(transparent)]
    Evaluation(#[from] RationalFunctionError),
    #[error(transparent)]
    Solver(#[from] SmtUnknown),
    #[error(transparent)]
    Model(#[from] ModelError),
}

/// Search an exact real SMT/CAD model and return its independently checked rational matrices.
///
/// All templates, including operands of `constraints`, have 1–4 rows and columns and
/// contain total rational polynomials in shared scalar names. Encode any other conditions
/// (including domain assumptions) explicitly in the quantifier-free `condition`. Scalar-only
/// auxiliaries may be real algebraic. Template variables omitted by the solver are set to zero.
///
/// `Ok(None)` proves infeasibility over the reals. An inconclusive solve or a sample whose
/// matrix coordinates cannot be certified rational is an error, not a proof of rational
/// infeasibility. This bounded search does not enumerate alternative rational samples.
pub fn find_matrix_witness(
    matrices: &BTreeMap<String, SymbolicExprMatrix>,
    constraints: &[MatrixWitnessConstraint],
    condition: &SmtFormula,
    limits: SmtLimits,
) -> Result<Option<BTreeMap<String, SymbolicExprMatrix>>, MatrixWitnessError> {
    if matrices.is_empty() {
        return Err(MatrixWitnessError::EmptyMatrices);
    }
    let outputs = matrices
        .iter()
        .map(|(name, matrix)| Ok((name, Parameterization::new(matrix)?)))
        .collect::<Result<Vec<_>, MatrixWitnessError>>()?;
    let constraints = prepare_constraints(constraints)?;
    let formula = SmtFormula::and_all(
        constraints
            .iter()
            .map(|constraint| constraint.formula.clone())
            .chain(std::iter::once(condition.clone())),
    );
    let model = match formula.solve_with_limits(limits)? {
        SmtResult::Unsat => return Ok(None),
        SmtResult::Unknown(error) => return Err(error.into()),
        SmtResult::Sat(model) => model,
    };
    if !model.satisfies(condition, limits)? {
        return Err(MatrixWitnessError::InvalidCandidate);
    }
    let mut coordinates = RationalCoordinates::new(&model);
    for constraint in constraints {
        let value = constraint.matrix.realize(&mut coordinates)?;
        if !constraint.predicate.holds(&value)? {
            return Err(MatrixWitnessError::InvalidCandidate);
        }
    }
    outputs
        .into_iter()
        .map(|(name, template)| Ok((name.clone(), template.realize(&mut coordinates)?)))
        .collect::<Result<_, _>>()
        .map(Some)
}

fn normalize_bound(value: BigRational) -> Result<BigRational, MatrixWitnessError> {
    if value.denom().is_zero() {
        return Err(MatrixWitnessError::InvalidBound);
    }
    let (numerator, denominator) = value.into_raw();
    Ok(BigRational::new(numerator, denominator))
}

struct PreparedConstraint<'a> {
    matrix: Parameterization,
    predicate: &'a Predicate,
    formula: SmtFormula,
}

fn prepare_constraints(
    constraints: &[MatrixWitnessConstraint],
) -> Result<Vec<PreparedConstraint<'_>>, MatrixWitnessError> {
    constraints
        .iter()
        .map(|constraint| {
            let matrix = Parameterization::new(&constraint.matrix)?;
            let predicate = &constraint.predicate;
            let formula = predicate.lower(&constraint.matrix)?;
            Ok(PreparedConstraint {
                matrix,
                predicate,
                formula,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests;
