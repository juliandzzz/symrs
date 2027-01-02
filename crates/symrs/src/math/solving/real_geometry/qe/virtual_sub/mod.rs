//! Exact radical-free virtual substitution over the real numbers.
//!
//! Each fiber is covered by the leftmost sector, the roots of the atom
//! polynomials, and the sectors immediately to their right. Guarded root
//! templates account for specialized degree drops and nonreal roots. Taylor
//! signs translate right-infinitesimal substitutions to polynomial atoms;
//! the result contains neither radicals nor infinitesimals.

pub mod formula_walk;
mod guarded;
mod roots;
mod signs;
mod test_points;
mod witness;

use crate::Symbol;
use crate::math::solving::real_algebraic::{RealAlgebraicError, RealAlgebraicLimits};
use crate::math::solving::real_geometry::formula::{Matrix, RealFormula};
use symrs_algebra::PolynomialError;
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationLimits,
    MultivariateFactorizationResource,
};
use thiserror::Error;

use self::formula_walk::{Visit, Walk};
use self::signs::substitute_atom;
use self::test_points::{TestPoint, TestSet};
use crate::math::solving::real_geometry::limits::{
    CadLimits, GeometryError, GeometryResource, Work,
};
pub(super) use guarded::eliminate;
use symrs_algebra::elimination::EliminationLimits;

pub use self::witness::find_univariate_witness;

/// Deterministic limits for generating a virtual-substitution result.
#[derive(Clone, Copy, Debug)]
pub struct VsLimits {
    max_steps: usize,
    max_terms: usize,
    max_coefficient_bits: u64,
    max_formula_depth: usize,
    algebraic: RealAlgebraicLimits,
    factorization: MultivariateFactorizationLimits,
}

impl Default for VsLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl VsLimits {
    /// Removes work budgets; representational limits and cancellation still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_steps: usize::MAX,
            max_terms: usize::MAX,
            max_coefficient_bits: u64::MAX,
            max_formula_depth: usize::MAX,
            algebraic: RealAlgebraicLimits::unbounded(),
            factorization: MultivariateFactorizationLimits::unbounded(),
        }
    }

    /// Limits total symbolic work, charging formula visits and polynomial term operations.
    #[must_use]
    pub const fn with_max_steps(mut self, value: usize) -> Self {
        self.max_steps = value;
        self
    }

    /// Limits terms per input or intermediate polynomial.
    #[must_use]
    pub const fn with_max_terms(mut self, value: usize) -> Self {
        self.max_terms = value;
        self
    }

    /// Limits the numerator and denominator sizes of retained rational coefficients.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, value: u64) -> Self {
        self.max_coefficient_bits = value;
        self
    }

    /// Limits the input matrix nesting depth (the root is at depth zero).
    #[must_use]
    pub const fn with_max_formula_depth(mut self, value: usize) -> Self {
        self.max_formula_depth = value;
        self
    }

    /// Limits materialization of a selected algebraic or rational witness.
    #[must_use]
    pub const fn with_algebraic_limits(mut self, value: RealAlgebraicLimits) -> Self {
        self.algebraic = value;
        self
    }

    /// Limits exact factorization of cubic atoms.
    #[must_use]
    pub const fn with_factorization_limits(
        mut self,
        value: MultivariateFactorizationLimits,
    ) -> Self {
        self.factorization = value;
        self
    }

    fn work(self) -> Work {
        Work::new(
            CadLimits::unbounded()
                .with_max_steps(self.max_steps)
                .with_elimination_limits(
                    EliminationLimits::unbounded().with_max_intermediate_terms(self.max_terms),
                )
                .with_real_algebraic_limits(
                    RealAlgebraicLimits::unbounded()
                        .with_max_coefficient_bits(self.max_coefficient_bits),
                ),
        )
    }
}

/// A local virtual-substitution work bound.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum VsResource {
    #[error("symbolic work")]
    Steps,
    #[error("polynomial term count")]
    Terms,
    #[error("rational coefficient bit length")]
    CoefficientBits,
    #[error("formula depth")]
    FormulaDepth,
    #[error("witness refinement count")]
    WitnessRefinements,
}

/// A case where virtual substitution did not return an exact result.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VsError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("virtual substitution requires a quantifier-free input matrix")]
    QuantifiedInput,
    #[error("virtual-substitution witness search requires univariate constraints")]
    NotUnivariate,
    #[error("degree {degree} in the eliminated variable exceeds the virtual-substitution fragment")]
    UnsupportedDegree { degree: u32 },
    #[error(
        "a cubic has no certified split into factors of degree at most two in the eliminated variable"
    )]
    IrreducibleCubic,
    #[error("virtual substitution exceeded the {resource} limit ({limit})")]
    ResourceLimit { resource: VsResource, limit: u64 },
    #[error("cubic factorization exceeded the {resource:?} limit ({limit})")]
    FactorizationLimit {
        resource: MultivariateFactorizationResource,
        limit: u64,
    },
    #[error(transparent)]
    Factorization(#[from] MultivariateFactorizationError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
    #[error(transparent)]
    Geometry(GeometryError),
}

impl From<GeometryError> for VsError {
    fn from(error: GeometryError) -> Self {
        match error {
            GeometryError::Cancelled(e) => Self::Cancelled(e),
            GeometryError::Polynomial(e) => Self::Polynomial(e),
            GeometryError::ResourceLimit { resource, limit } => {
                let resource = match resource {
                    GeometryResource::Steps => VsResource::Steps,
                    GeometryResource::Terms => VsResource::Terms,
                    GeometryResource::CoefficientBits => VsResource::CoefficientBits,
                    _ => return Self::Geometry(error),
                };
                Self::ResourceLimit { resource, limit }
            }
            other => Self::Geometry(other),
        }
    }
}

/// Result of a bounded virtual-substitution computation.
pub type Result<T> = std::result::Result<T, VsError>;

/// Eliminates `exists variable. matrix`, leaving a quantifier-free formula in the other variables.
///
/// Atoms may have degree at most two in `variable`, or degree three with a
/// certified rational polynomial factorization into factors of degree at most
/// two in `variable`. Other variables are kept symbolic. Boolean connectives
/// have their usual semantics; degree is tested on each atom before rewriting.
///
/// # Errors
///
/// Returns an error for nested quantifiers, unsupported degrees/factorizations,
/// or exhausted bounds. No partial formula is returned.
pub fn eliminate_exists(
    matrix: &RealFormula,
    variable: &Symbol,
    limits: VsLimits,
) -> Result<RealFormula> {
    symrs_core::check_cancelled()?;
    let mut work = limits.work();
    let mut tests = TestSet::default();
    for event in Walk::new(matrix) {
        if let Visit::Enter(node, depth) = event {
            if depth > limits.max_formula_depth {
                return Err(VsError::ResourceLimit {
                    resource: VsResource::FormulaDepth,
                    limit: limits.max_formula_depth as u64,
                });
            }
            work.step(1)?;
            match node {
                RealFormula::Atom(atom) => {
                    tests.insert(atom.polynomial(), variable, limits, &mut work)?
                }
                RealFormula::Exists(..) | RealFormula::ForAll(..) => {
                    return Err(VsError::QuantifiedInput);
                }
                _ => {}
            }
        }
    }

    // Check the original atoms before reducing Boolean connectives to NNF.
    let (_, matrix) = matrix.prenex()?;
    Ok(RealFormula::from_matrix(exists_at_points(
        &matrix, &tests, &mut work,
    )?))
}

/// The hybrid planner has already checked the degree of every atom.
pub(super) fn eliminate_low_degree(
    quantifier: &super::Quantifier,
    matrix: &Matrix,
    work: &mut Work,
) -> std::result::Result<Matrix, GeometryError> {
    if matches!(matrix, Matrix::Atom(_))
        && let Some(result) = eliminate(quantifier, matrix, work)?
    {
        return Ok(result);
    }
    let universal = matches!(quantifier, super::Quantifier::ForAll(_));
    let negated;
    let body = if universal {
        negated = matrix.clone().negated();
        &negated
    } else {
        matrix
    };
    let mut tests = TestSet::default();
    for event in Walk::new(body) {
        if let Visit::Enter(Matrix::Atom(atom), _) = event {
            tests.insert_low_degree(atom.polynomial(), quantifier.variable(), work)?;
        }
    }
    let result = exists_at_points(body, &tests, work)?;
    Ok(if universal { result.negated() } else { result })
}

fn exists_at_points(
    matrix: &Matrix,
    tests: &TestSet<'_>,
    work: &mut Work,
) -> std::result::Result<Matrix, GeometryError> {
    let mut cases = Vec::new();
    for (point, guard) in tests.points() {
        work.step(1)?;
        let value = substitute(matrix, tests, point, work)?;
        let value = match guard {
            Some(guard) if !matches!(value, Matrix::Constant(false)) => {
                Matrix::and_all([guard.clone(), value])
            }
            _ => value,
        };
        match value {
            Matrix::Constant(true) => return Ok(Matrix::Constant(true)),
            Matrix::Constant(false) => {}
            _ => cases.push(value),
        }
    }
    Ok(Matrix::or_all(cases))
}

fn substitute(
    matrix: &Matrix,
    tests: &TestSet<'_>,
    point: TestPoint<'_>,
    work: &mut Work,
) -> std::result::Result<Matrix, GeometryError> {
    use Matrix::*;
    let mut walk = Walk::new(matrix);
    let mut values = Vec::<Matrix>::new();
    while let Some(event) = walk.next() {
        let (node, count) = match event {
            Visit::Enter(..) => {
                work.step(1)?;
                continue;
            }
            Visit::Leave(node, count) => (node, count),
        };
        let value = match node {
            Constant(value) => Constant(*value),
            Atom(atom) => {
                substitute_atom(atom, tests.coefficients(atom.polynomial()), point, work)?
            }
            And(_) | Or(_) => {
                let children = values.split_off(values.len() - count);
                Matrix::junction(children, matches!(node, Or(_)))
            }
        };
        walk.skip_siblings_if(|parent| {
            matches!(
                (parent, &value),
                (And(_), Constant(false)) | (Or(_), Constant(true))
            )
        });
        values.push(value);
    }
    Ok(values.pop().expect("root formula"))
}

#[cfg(test)]
mod tests;
