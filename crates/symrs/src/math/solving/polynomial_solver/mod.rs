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
pub mod real_polynomial_solver;
mod real_roots;
pub mod zero_dimensional_solver;

pub use real_roots::{
    AlgebraicExpressionRootError, evaluate_real_algebraic_expression,
    real_roots_of_algebraic_expression,
};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;
    use num_bigint::BigInt;

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("test expression is a polynomial")
    }

    fn variable(name: &str) -> Expr {
        Expr::symbol(name)
    }

    fn power(name: &str, exponent: u32) -> Expr {
        Expr::pow(variable(name), exponent).expect("test power is nonnegative")
    }

    fn sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
        Expr::add(terms)
    }

    fn product(factors: impl IntoIterator<Item = Expr>) -> Expr {
        Expr::mul(factors)
    }

    fn symbol(name: &str) -> Symbol {
        Symbol::new(name)
    }

    fn q(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }

    fn rows(values: &[&[(i64, i64)]]) -> Vec<Vec<BigRational>> {
        values
            .iter()
            .map(|row| row.iter().map(|(n, d)| q(*n, *d)).collect())
            .collect()
    }

    #[test]
    fn solves_linear_and_nonlinear_systems_exactly() {
        let f = polynomial(sum([variable("x"), variable("y"), Expr::integer(-3)]));
        let g = polynomial(sum([
            variable("x"),
            product([Expr::integer(-1), variable("y")]),
            Expr::integer(-1),
        ]));
        let linear = solve_polynomial_system(&[f, g], &[symbol("x"), symbol("y")])
            .expect("linear ideal is zero-dimensional");
        assert_eq!(linear.solutions(), rows(&[&[(2, 1), (1, 1)]]));
        assert!(!linear.is_unit_ideal());

        let circle = polynomial(sum([power("x", 2), power("y", 2), Expr::integer(-5)]));
        let line = polynomial(sum([
            variable("x"),
            product([Expr::integer(-1), variable("y")]),
            Expr::integer(-1),
        ]));
        let nonlinear = solve_polynomial_system(&[circle, line], &[symbol("x"), symbol("y")])
            .expect("nonlinear zero-dimensional ideal");
        assert_eq!(
            nonlinear.solutions(),
            rows(&[&[(-1, 1), (-2, 1)], &[(2, 1), (1, 1)]])
        );
    }

    #[test]
    fn distinguishes_unit_ideals_from_proper_ideals_without_rational_points() {
        let irrational = polynomial(sum([power("x", 2), Expr::integer(-2)]));
        let no_rational_points = solve_polynomial_system(&[irrational], &[symbol("x")])
            .expect("x squared minus two is zero-dimensional");
        assert!(no_rational_points.solutions().is_empty());
        assert!(!no_rational_points.is_unit_ideal());

        let x = polynomial(variable("x"));
        let one_minus_x = polynomial(sum([
            Expr::integer(1),
            product([Expr::integer(-1), variable("x")]),
        ]));
        let unit = solve_polynomial_system(&[x, one_minus_x], &[symbol("x")])
            .expect("inconsistent equations generate the unit ideal");
        assert!(unit.solutions().is_empty());
        assert!(unit.is_unit_ideal());

        let no_rational_points = polynomial(sum([power("x", 2), Expr::integer(1)]));
        let proper = solve_polynomial_system(&[no_rational_points], &[symbol("x")])
            .expect("x squared plus one is proper and zero-dimensional");
        assert!(proper.solutions().is_empty());
        assert!(!proper.is_unit_ideal());
    }

    #[test]
    fn handles_independent_roots_repeated_roots_and_mixed_algebraic_roots() {
        let x_roots = polynomial(sum([power("x", 2), Expr::integer(-1)]));
        let y_roots = polynomial(sum([power("y", 2), Expr::integer(-4)]));
        let independent = solve_polynomial_system(&[x_roots, y_roots], &[symbol("x"), symbol("y")])
            .expect("independent univariate factors");
        assert_eq!(
            independent.solutions(),
            rows(&[
                &[(-1, 1), (-2, 1)],
                &[(-1, 1), (2, 1)],
                &[(1, 1), (-2, 1)],
                &[(1, 1), (2, 1)],
            ])
        );

        let x_squared = polynomial(power("x", 2));
        let y_minus_x = polynomial(sum([
            variable("y"),
            product([Expr::integer(-1), variable("x")]),
        ]));
        let repeated =
            solve_polynomial_system(&[x_squared, y_minus_x], &[symbol("x"), symbol("y")])
                .expect("non-radical zero-dimensional ideal");
        assert_eq!(repeated.solutions(), rows(&[&[(0, 1), (0, 1)]]));

        let irrational_quadratic = sum([power("x", 2), Expr::integer(-2)]);
        let repeated_rational = Expr::pow(
            sum([
                product([Expr::integer(2), variable("x")]),
                Expr::integer(-1),
            ]),
            2,
        )
        .expect("square of a polynomial");
        let mixed = polynomial(product([irrational_quadratic, repeated_rational]));
        let mixed_roots = solve_polynomial_system(&[mixed], &[symbol("x")])
            .expect("rational and irrational roots coexist");
        assert_eq!(mixed_roots.solutions(), rows(&[&[(1, 2)]]));
    }

    #[test]
    fn extracts_many_and_nonintegral_rational_roots_once() {
        let repeated_half = polynomial(sum([
            product([Expr::integer(4), power("x", 2)]),
            product([Expr::integer(-4), variable("x")]),
            Expr::integer(1),
        ]));
        let half = solve_polynomial_system(&[repeated_half], &[symbol("x")])
            .expect("nonintegral repeated rational root");
        assert_eq!(half.solutions(), rows(&[&[(1, 2)]]));

        let factors = [-4, -3, -2, -1, 1, 2, 3, 4]
            .into_iter()
            .map(|root| sum([variable("x"), Expr::integer(-root)]))
            .collect::<Vec<_>>();
        let many_roots = polynomial(product(factors));
        let many = solve_polynomial_system(&[many_roots], &[symbol("x")])
            .expect("all eight rational roots");
        let expected = [-4, -3, -2, -1, 1, 2, 3, 4]
            .into_iter()
            .map(|root| vec![q(root, 1)])
            .collect::<Vec<_>>();
        assert_eq!(many.solutions(), expected);
    }

    #[test]
    fn specializes_exactly_and_returns_rows_in_declared_variable_order() {
        let f = polynomial(sum([variable("x"), variable("y"), Expr::integer(-3)]));
        let g = polynomial(sum([
            variable("x"),
            product([Expr::integer(-1), variable("y")]),
            Expr::integer(-1),
        ]));
        let redundant = f.add(&g);
        let ordered = solve_polynomial_system(
            &[f.clone(), g.clone(), redundant.clone(), f.clone()],
            &[symbol("y"), symbol("x")],
        )
        .expect("reordered, redundant generators and variables");
        assert_eq!(ordered.solutions(), rows(&[&[(1, 1), (2, 1)]]));
        assert_eq!(ordered.variables(), &[symbol("y"), symbol("x")]);

        let reordered = solve_polynomial_system(&[redundant, g, f], &[symbol("x"), symbol("y")])
            .expect("generator order does not change the point set");
        assert_eq!(reordered.solutions(), rows(&[&[(2, 1), (1, 1)]]));
    }

    #[test]
    fn reports_positive_dimension_instead_of_claiming_a_finite_solution_set() {
        let xy = polynomial(product([variable("x"), variable("y")]));
        let error = solve_polynomial_system(&[xy], &[symbol("x"), symbol("y")])
            .expect_err("xy equals zero has positive dimension");
        assert_eq!(error, PolynomialSolveError::NonZeroDimensional);

        let sum_of_squares = polynomial(sum([power("x", 2), power("y", 2)]));
        let error = solve_polynomial_system(&[sum_of_squares], &[symbol("x"), symbol("y")])
            .expect_err("a positive-dimensional variety may have only finitely many Q-points");
        assert_eq!(error, PolynomialSolveError::NonZeroDimensional);
    }

    #[test]
    fn handles_zero_generators_zero_variables_and_invalid_declarations() {
        let empty_ring = solve_polynomial_system(&[], &[]).expect("Q^0 has one point");
        assert_eq!(empty_ring.solutions(), &[Vec::<BigRational>::new()]);

        let zero_generator = Polynomial::zero();
        let constant_zero = solve_polynomial_system(std::slice::from_ref(&zero_generator), &[])
            .expect("zero equation over Q^0");
        assert_eq!(constant_zero.solutions(), &[Vec::<BigRational>::new()]);

        let unit = solve_polynomial_system(&[Polynomial::one()], &[])
            .expect("nonzero constant over Q^0 is inconsistent");
        assert!(unit.solutions().is_empty());
        assert!(unit.is_unit_ideal());

        let error = solve_polynomial_system(&[zero_generator], &[symbol("x")])
            .expect_err("zero ideal in Q[x] is not zero-dimensional");
        assert_eq!(error, PolynomialSolveError::NonZeroDimensional);

        let duplicate = solve_polynomial_system(&[], &[symbol("x"), symbol("x")])
            .expect_err("duplicate declarations are invalid");
        assert!(matches!(
            duplicate,
            PolynomialSolveError::DuplicateVariable(_)
        ));

        let undeclared = solve_polynomial_system(&[polynomial(variable("x"))], &[symbol("y")])
            .expect_err("generator variables must be declared");
        assert!(matches!(
            undeclared,
            PolynomialSolveError::UndeclaredVariable(_)
        ));
    }

    #[test]
    fn resource_limits_report_errors_without_partial_solution_sets() {
        let composite_constant = polynomial(sum([power("x", 2), Expr::integer(-4)]));
        let limits = PolynomialSolverLimits {
            max_factorization_steps: 0,
            ..PolynomialSolverLimits::default()
        };
        let factor_error =
            solve_polynomial_system_with_limits(&[composite_constant], &[symbol("x")], limits)
                .expect_err("integer factorization must respect its work bound");
        assert!(matches!(
            factor_error,
            PolynomialSolveError::ResourceLimit {
                resource: PolynomialSolverResource::FactorizationSteps,
                ..
            }
        ));

        let roots = polynomial(sum([power("x", 2), Expr::integer(-1)]));
        let limits = PolynomialSolverLimits {
            max_rational_root_candidates: 1,
            ..PolynomialSolverLimits::default()
        };
        let candidate_error = solve_polynomial_system_with_limits(
            std::slice::from_ref(&roots),
            &[symbol("x")],
            limits,
        )
        .expect_err("root enumeration must respect its candidate bound");
        assert!(matches!(
            candidate_error,
            PolynomialSolveError::ResourceLimit {
                resource: PolynomialSolverResource::RationalRootCandidates,
                ..
            }
        ));

        let limits = PolynomialSolverLimits {
            max_specialization_branches: 0,
            ..PolynomialSolverLimits::default()
        };
        let branch_error = solve_polynomial_system_with_limits(
            &[polynomial(sum([variable("x"), Expr::integer(-1)]))],
            &[symbol("x")],
            limits,
        )
        .expect_err("specialization must respect its branch bound");
        assert!(matches!(
            branch_error,
            PolynomialSolveError::ResourceLimit {
                resource: PolynomialSolverResource::SpecializationBranches,
                ..
            }
        ));

        let limits = PolynomialSolverLimits {
            max_solutions: 1,
            ..PolynomialSolverLimits::default()
        };
        let solution_error = solve_polynomial_system_with_limits(&[roots], &[symbol("x")], limits)
            .expect_err("solution enumeration must respect its output bound");
        assert!(matches!(
            solution_error,
            PolynomialSolveError::ResourceLimit {
                resource: PolynomialSolverResource::Solutions,
                ..
            }
        ));
    }

    #[test]
    fn zero_variable_system_respects_solution_bound() {
        let limits = PolynomialSolverLimits {
            max_solutions: 0,
            ..PolynomialSolverLimits::default()
        };
        let error = solve_polynomial_system_with_limits(&[], &[], limits)
            .expect_err("the single empty tuple exceeds a zero solution bound");
        assert!(matches!(
            error,
            PolynomialSolveError::ResourceLimit {
                resource: PolynomialSolverResource::Solutions,
                ..
            }
        ));
    }
}
