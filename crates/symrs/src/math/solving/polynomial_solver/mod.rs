//! Exact rational solutions of zero-dimensional polynomial ideals.
//!
//! The solver uses the existing reduced lexicographic Gröbner basis, exact
//! specialization, and the rational-root theorem. Integer factorization is
//! deterministic trial division and is explicitly resource bounded.

use std::{
    collections::{BTreeMap, HashSet},
    time::{Duration, Instant},
};

use num_rational::BigRational;
use thiserror::Error;

use crate::math::{GroebnerBasisError, GroebnerLimits, GroebnerResource};
use crate::{Polynomial, Symbol};

use context::SolverContext;
use fiber::{compute_basis, solve_fiber, vanishes_at};

mod context;
mod fiber;
mod rational_roots;

#[cfg(test)]
mod tests;

/// Work bounds for exact rational-point solving.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PolynomialSolverLimits {
    /// Bounds for every Gröbner basis computation performed by the solver.
    pub groebner: GroebnerLimits,
    /// Maximum recursive solving calls, including the initial call.
    pub max_recursive_calls: usize,
    /// Maximum rational-root branches specialized across the whole solve.
    pub max_specialization_branches: usize,
    /// Maximum trial-divisor attempts across all integer factorizations.
    pub max_factorization_steps: usize,
    /// Maximum positive divisors generated for either integer coefficient.
    pub max_integer_divisors: usize,
    /// Maximum signed rational-root candidates considered.
    pub max_rational_root_candidates: usize,
    /// Maximum distinct rational solution tuples returned.
    pub max_solutions: usize,
}

impl Default for PolynomialSolverLimits {
    fn default() -> Self {
        Self {
            groebner: GroebnerLimits::default(),
            max_recursive_calls: 10_000,
            max_specialization_branches: 100_000,
            max_factorization_steps: 250_000,
            max_integer_divisors: 100_000,
            max_rational_root_candidates: 100_000,
            max_solutions: 10_000,
        }
    }
}

/// A solver-specific work bound that was exhausted.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum PolynomialSolverResource {
    /// Too many recursive fiber computations were required.
    #[error("recursive-call count")]
    RecursiveCalls,
    /// Too many rational-root branches were specialized.
    #[error("specialization-branch count")]
    SpecializationBranches,
    /// Integer trial division exceeded its work budget.
    #[error("integer-factorization steps")]
    FactorizationSteps,
    /// A coefficient had too many positive divisors to enumerate.
    #[error("integer-divisor count")]
    IntegerDivisors,
    /// Too many signed rational-root candidates were considered.
    #[error("rational-root candidate count")]
    RationalRootCandidates,
    /// Too many distinct solution tuples were found.
    #[error("solution count")]
    Solutions,
    /// An exact rational or integer coefficient exceeded the configured bit bound.
    #[error("coefficient bit length")]
    CoefficientBits,
    /// An intermediate sparse polynomial exceeded the configured term bound.
    #[error("polynomial term count")]
    PolynomialTerms,
}

/// Errors from solving a polynomial system over Q.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum PolynomialSolveError {
    /// The ideal has positive dimension over the algebraic closure.
    #[error("polynomial ideal is not zero-dimensional")]
    NonZeroDimensional,
    /// The declared variable list contains a duplicate symbol name.
    #[error("variable declaration contains duplicate symbol {0}")]
    DuplicateVariable(String),
    /// A generator uses a variable absent from the declared variable list.
    #[error("generator uses undeclared variable {0}")]
    UndeclaredVariable(String),
    /// Solver-specific or Gröbner work exhausted a finite resource bound.
    #[error("polynomial solver exceeded the {resource} resource limit ({limit})")]
    ResourceLimit {
        /// The exhausted solver resource.
        resource: PolynomialSolverResource,
        /// The configured bound.
        limit: u64,
    },
    /// Exact Gröbner-basis construction failed or exhausted one of its limits.
    #[error(transparent)]
    Groebner(#[from] GroebnerBasisError),
    /// An internal algebraic invariant was violated.
    #[error("internal polynomial-solver invariant failed: {0}")]
    InvariantViolation(&'static str),
}

/// Work counters and timings collected by one completed solve.
#[derive(Clone, Debug, Default)]
pub struct PolynomialSolverStats {
    /// Number of reduced Gröbner bases constructed, including specialized fibers.
    pub groebner_computations: usize,
    /// Total time spent in those Gröbner basis computations.
    pub groebner_time: Duration,
    /// Number of recursive solving calls, including the initial call.
    pub recursive_calls: usize,
    /// Number of rational coordinate roots used as specialization branches.
    pub specialization_branches: usize,
    /// Total trial-divisor attempts used to factor integer coefficients.
    pub factorization_steps: usize,
    /// Number of signed rational-root candidates considered.
    pub rational_root_candidates: usize,
    /// Number of distinct roots accepted from all elimination polynomials.
    pub rational_roots_found: usize,
    /// Time spent clearing denominators, factoring, enumerating, and testing roots.
    pub rational_root_extraction_time: Duration,
    /// Inclusive time spent specializing branches and recursively solving fibers.
    /// This overlaps the Gröbner and root-extraction timings of descendant calls.
    pub recursive_specialization_time: Duration,
    /// Number of final tuples checked against the original generators.
    pub solutions_verified: usize,
    /// Time spent verifying final tuples by exact substitution.
    pub verification_time: Duration,
    /// Largest checked intermediate polynomial term count.
    pub max_intermediate_terms: usize,
    /// Largest aggregate basis term count observed.
    pub peak_basis_terms: usize,
    /// Largest coefficient numerator or denominator bit length observed.
    pub max_coefficient_bits: u64,
}

/// Complete, distinct rational solutions of a zero-dimensional ideal.
///
/// Each solution row follows the caller's declared variable order. The empty
/// tuple is the unique point of Q^0 when the zero-variable ideal is zero.
#[derive(Clone, Debug)]
pub struct PolynomialSolutionSet {
    variables: Vec<Symbol>,
    solutions: Vec<Vec<BigRational>>,
    unit_ideal: bool,
    statistics: PolynomialSolverStats,
}

impl PolynomialSolutionSet {
    /// Returns the declared variables in the order used by every solution row.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Returns all distinct rational solution tuples in deterministic order.
    pub fn solutions(&self) -> &[Vec<BigRational>] {
        &self.solutions
    }

    /// Returns whether the generated ideal is the unit ideal.
    ///
    /// An empty solution set with this flag false means a proper zero-dimensional
    /// ideal has no Q-rational points; it does not assert absence of algebraic points.
    pub fn is_unit_ideal(&self) -> bool {
        self.unit_ideal
    }

    /// Returns counts and timings from the completed exact computation.
    pub fn statistics(&self) -> &PolynomialSolverStats {
        &self.statistics
    }
}

/// Solves a zero-dimensional polynomial ideal over Q using default finite limits.
///
/// The variables may be declared in any order; solution rows use that order,
/// while elimination uses the existing symbol-name-sorted pure lexicographic order.
pub fn solve_polynomial_system(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<PolynomialSolutionSet, PolynomialSolveError> {
    solve_polynomial_system_with_limits(generators, variables, PolynomialSolverLimits::default())
}

/// Solves a zero-dimensional polynomial ideal over Q using caller-selected limits.
pub fn solve_polynomial_system_with_limits(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: PolynomialSolverLimits,
) -> Result<PolynomialSolutionSet, PolynomialSolveError> {
    let mut declared = HashSet::with_capacity(variables.len());
    for variable in variables {
        if !declared.insert(variable.clone()) {
            return Err(PolynomialSolveError::DuplicateVariable(
                variable.name().to_owned(),
            ));
        }
    }
    for generator in generators {
        for variable in generator.variables() {
            if !declared.contains(variable) {
                return Err(PolynomialSolveError::UndeclaredVariable(
                    variable.name().to_owned(),
                ));
            }
        }
    }
    if variables.len() > limits.groebner.max_variables {
        return Err(GroebnerBasisError::ResourceLimit {
            resource: GroebnerResource::Variables,
            limit: u64::try_from(limits.groebner.max_variables).unwrap_or(u64::MAX),
        }
        .into());
    }

    let mut ordered_variables = variables.to_vec();
    ordered_variables.sort_unstable();
    let mut context = SolverContext::new(limits);
    let basis = compute_basis(generators.iter().cloned(), &mut context)?;
    let unit_ideal = basis.is_unit_ideal();
    let mut ordered_solutions = if unit_ideal {
        Vec::new()
    } else {
        solve_fiber(&basis, &ordered_variables, &mut context)?
    };

    let verification_start = Instant::now();
    for solution in &ordered_solutions {
        if solution.len() != ordered_variables.len() {
            return Err(PolynomialSolveError::InvariantViolation(
                "solution tuple has the wrong coordinate count",
            ));
        }
        for generator in generators {
            if !vanishes_at(generator, &ordered_variables, solution, &mut context)? {
                return Err(PolynomialSolveError::InvariantViolation(
                    "computed tuple does not satisfy an original generator",
                ));
            }
        }
        context.statistics.solutions_verified += 1;
    }
    context.statistics.verification_time = verification_start.elapsed();

    let ordered_positions = ordered_variables
        .iter()
        .enumerate()
        .map(|(index, variable)| (variable, index))
        .collect::<BTreeMap<_, _>>();
    let mut solutions = ordered_solutions
        .drain(..)
        .map(|solution| {
            variables
                .iter()
                .map(|variable| solution[ordered_positions[variable]].clone())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    solutions.sort_unstable();
    solutions.dedup();

    Ok(PolynomialSolutionSet {
        variables: variables.to_vec(),
        solutions,
        unit_ideal,
        statistics: context.statistics,
    })
}
