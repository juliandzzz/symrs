//! Bounded, radical-free virtual substitution over the real numbers.
//!
//! Each fiber is covered by the leftmost sector, the roots of the atom
//! polynomials, and the sectors immediately to their right. Guarded root
//! templates account for specialized degree drops and nonreal roots. Taylor
//! signs translate right-infinitesimal substitutions to polynomial atoms;
//! the result contains neither radicals nor infinitesimals.

mod polynomials;
mod signs;
mod test_points;
mod witness;

use symrs::Symbol;
use symrs::math::real_geometry::formula::RealFormula;
use symrs::math::solving::real_algebraic::{RealAlgebraicError, RealAlgebraicLimits};
use symrs_algebra::PolynomialError;
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationError, MultivariateFactorizationLimits,
    MultivariateFactorizationResource,
};
use thiserror::Error;

use self::polynomials::Work;
use self::signs::substitute_atom;
use self::test_points::{TestPoint, TestSet};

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
        Self {
            max_steps: 100_000,
            max_terms: 256,
            max_coefficient_bits: 16_384,
            max_formula_depth: 64,
            algebraic: RealAlgebraicLimits::default(),
            factorization: MultivariateFactorizationLimits::default(),
        }
    }
}

impl VsLimits {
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
    let mut work = Work::new(limits);
    let mut tests = TestSet::default();
    collect_atoms(matrix, variable, &mut tests, &mut work, 0)?;

    let mut cases = Vec::new();
    for point in tests.points() {
        let value = substitute(matrix, &tests, point, &mut work)?;
        let value = match point.root() {
            Some(root) if !matches!(value, RealFormula::False) => {
                work.charge(root.guard_cost)?;
                RealFormula::and_all([root.guard.clone(), value])
            }
            _ => value,
        };
        match value {
            RealFormula::True => return Ok(RealFormula::True),
            RealFormula::False => {}
            _ => cases.push(value),
        }
    }
    Ok(RealFormula::or_all(cases))
}

fn collect_atoms<'a>(
    matrix: &'a RealFormula,
    variable: &Symbol,
    tests: &mut TestSet<'a>,
    work: &mut Work,
    depth: usize,
) -> Result<()> {
    use RealFormula::*;
    work.visit(depth)?;
    match matrix {
        Atom(atom) => tests.insert(atom.polynomial(), variable, work),
        And(children) | Or(children) => children
            .iter()
            .try_for_each(|child| collect_atoms(child, variable, tests, work, depth + 1)),
        Not(child) => collect_atoms(child, variable, tests, work, depth + 1),
        Implies(lhs, rhs) => {
            collect_atoms(lhs, variable, tests, work, depth + 1)?;
            collect_atoms(rhs, variable, tests, work, depth + 1)
        }
        Exists(..) | ForAll(..) => Err(VsError::QuantifiedInput),
        True | False => Ok(()),
    }
}

fn substitute(
    matrix: &RealFormula,
    tests: &TestSet<'_>,
    point: TestPoint<'_>,
    work: &mut Work,
) -> Result<RealFormula> {
    use RealFormula::*;
    work.charge(1)?;
    Ok(match matrix {
        True => True,
        False => False,
        Atom(atom) => substitute_atom(atom, tests.coefficients(atom.polynomial()), point, work)?,
        Not(child) => !substitute(child, tests, point, work)?,
        Implies(lhs, rhs) => {
            let lhs = substitute(lhs, tests, point, work)?;
            match lhs {
                False => True,
                True => substitute(rhs, tests, point, work)?,
                _ => RealFormula::or_all([!lhs, substitute(rhs, tests, point, work)?]),
            }
        }
        And(children) | Or(children) => {
            let disjunction = matches!(matrix, Or(_));
            let mut cases = Vec::new();
            for child in children {
                match (disjunction, substitute(child, tests, point, work)?) {
                    (true, True) => return Ok(True),
                    (false, False) => return Ok(False),
                    (_, True | False) => {}
                    (_, value) => cases.push(value),
                }
            }
            if disjunction {
                RealFormula::or_all(cases)
            } else {
                RealFormula::and_all(cases)
            }
        }
        Exists(..) | ForAll(..) => unreachable!("input matrix checked before substitution"),
    })
}

#[cfg(test)]
mod tests;
