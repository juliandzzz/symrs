//! Exact real solutions for polynomial graphs and triangular finite systems.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{
    FactorizationError, FactorizationLimits, FactorizationOutcome, FactorizationResource,
    PolynomialUtilityOutcome, coefficient_in_variable, factor_univariate_polynomial_with_limits,
};
use symrs_core::WorkGuard;
use thiserror::Error;

use crate::math::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, RealAlgebraic, RealAlgebraicError,
    RealAlgebraicLimits, RealAlgebraicResource, real_roots_with_limits,
};
use crate::{Expr, ExprError, Polynomial, Symbol};

/// Solves a quadratic in one coordinate with a nonzero constant leading
/// coefficient. Other coordinates are free real parameters. Each branch
/// carries the real square root's domain. Returns `None` outside this class.
pub fn real_quadratic_branches(
    polynomial: &Polynomial,
    variable: &Symbol,
) -> Result<Option<Vec<Expr>>, ExprError> {
    if polynomial_degree(polynomial, variable) != 2 {
        return Ok(None);
    }
    let expression = polynomial.to_expr();
    let coefficient = |power| match coefficient_in_variable(&expression, variable, power) {
        PolynomialUtilityOutcome::Value(coefficient) => coefficient,
        _ => unreachable!("an unconditional rational polynomial has coefficients"),
    };
    let quadratic = coefficient(2);
    let Some(leading) = quadratic.as_rational() else {
        return Ok(None);
    };
    let minus_inverse = -leading.recip();
    let center = Expr::mul([
        Expr::from_normalized_rational(&minus_inverse / BigRational::from_integer(2.into())),
        coefficient(1),
    ]);
    let radicand = Expr::add([
        Expr::pow(center.clone(), 2).expect("square is defined"),
        Expr::mul([
            Expr::from_normalized_rational(minus_inverse),
            coefficient(0),
        ]),
    ]);
    let offset = match Expr::pow_rational(radicand, BigRational::new(1.into(), 2.into())) {
        Ok(value) => value,
        Err(ExprError::NegativeBaseEvenDenominator) => return Ok(Some(Vec::new())),
        Err(error) => return Err(error),
    };
    if offset.as_rational().is_some_and(Zero::is_zero) {
        return Ok(Some(vec![center]));
    }
    Ok(Some(vec![
        Expr::add([center.clone(), offset.clone()]),
        Expr::add([center, Expr::mul([Expr::integer(-1), offset])]),
    ]))
}

/// Optional work limits for exact real polynomial-system solving.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RealPolynomialSolverLimits {
    /// Limits for lexicographic Gröbner elimination.
    pub groebner: GroebnerLimits,
    /// Limits for root isolation and algebraic arithmetic.
    pub algebraic: RealAlgebraicLimits,
    /// Maximum number of fully verified real solution tuples.
    pub max_solutions: usize,
    /// Maximum number of partial tuples visited during triangular back-substitution.
    pub max_branches: usize,
}

impl Default for RealPolynomialSolverLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl RealPolynomialSolverLimits {
    /// Removes work limits, including those of nested solvers. Cancellation still applies.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            groebner: super::super::real_algebraic::UNBOUNDED_GROEBNER,
            algebraic: RealAlgebraicLimits::unbounded(),
            max_solutions: usize::MAX,
            max_branches: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_groebner(mut self, value: GroebnerLimits) -> Self {
        self.groebner = value;
        self
    }

    #[must_use]
    pub const fn with_algebraic(mut self, value: RealAlgebraicLimits) -> Self {
        self.algebraic = value;
        self
    }

    #[must_use]
    pub const fn with_max_solutions(mut self, value: usize) -> Self {
        self.max_solutions = value;
        self
    }

    #[must_use]
    pub const fn with_max_branches(mut self, value: usize) -> Self {
        self.max_branches = value;
        self
    }
}

/// A finite work bound reached by the real solver.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum RealPolynomialSolverResource {
    /// More candidate partial tuples were required than allowed.
    #[error("candidate branch count")]
    Branches,
    /// More verified real solution tuples were found than allowed.
    #[error("solution count")]
    Solutions,
    /// Exact decomposition of a coordinate eliminant reached a resource bound.
    #[error("coordinate factorization {0}")]
    Factorization(FactorizationResource),
}

/// Errors from exact real polynomial-system solving.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum RealPolynomialSolveError {
    /// The active cancellation scope was interrupted or timed out.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// A variable was declared more than once.
    #[error("variable {0} was declared more than once")]
    DuplicateVariable(String),
    /// A generator uses a symbol absent from the declared variable list.
    #[error("generator uses undeclared variable {0}")]
    UndeclaredVariable(String),
    /// The ideal has positive dimension and therefore is not a finite solution problem.
    #[error("polynomial ideal is not zero-dimensional")]
    NonZeroDimensional,
    /// The system is zero-dimensional but not in the implemented triangular subclass.
    #[error("unsupported algebraic extension while solving for {variable}")]
    UnsupportedAlgebraicExtension {
        /// Variable whose required root has coefficients in a non-rational algebraic extension.
        variable: String,
    },
    /// A finite explicit solver limit stopped the calculation; no partial set is returned.
    #[error("real polynomial solve exceeded the {resource} limit ({limit})")]
    ResourceLimit {
        /// The exhausted work bound.
        resource: RealPolynomialSolverResource,
        /// The configured maximum.
        limit: u64,
    },
    /// Exact Gröbner-basis computation failed or reached one of its limits.
    #[error(transparent)]
    Groebner(#[from] GroebnerBasisError),
    /// Exact factorization of a coordinate eliminant failed.
    #[error(transparent)]
    Factorization(#[from] FactorizationError),
    /// Exact root isolation or algebraic arithmetic failed or reached one of its limits.
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
    /// An internal ideal, tuple, or exact-verification invariant failed.
    #[error("real polynomial solver invariant failed: {0}")]
    InvariantViolation(&'static str),
}

/// A complete set of distinct real solutions for the supported triangular class.
#[derive(Clone, Debug)]
pub struct RealPolynomialSolutionSet {
    variables: Vec<Symbol>,
    solutions: Vec<Vec<RealAlgebraic>>,
    unit_ideal: bool,
}

impl RealPolynomialSolutionSet {
    /// Solves a zero-dimensional real polynomial system in the supported triangular class.
    ///
    /// The lexicographic Gröbner basis must provide, for each variable in reverse
    /// name order, either a univariate rational eliminant or a relation with a
    /// nonzero rational coefficient on that variable and a polynomial remainder
    /// in later variables. All returned tuples are verified against the original
    /// generators. Unsupported algebraic extensions and resource exhaustion are
    /// errors, never partial solution sets.
    pub fn solve_with_limits(
        generators: &[Polynomial],
        variables: &[Symbol],
        limits: RealPolynomialSolverLimits,
    ) -> Result<Self, RealPolynomialSolveError> {
        crate::check_cancelled()?;
        for (index, variable) in variables.iter().enumerate() {
            crate::check_cancelled()?;
            if variables[..index].contains(variable) {
                return Err(RealPolynomialSolveError::DuplicateVariable(
                    variable.name().to_owned(),
                ));
            }
        }
        for generator in generators {
            crate::check_cancelled()?;
            for variable in generator.variables() {
                if !variables.contains(variable) {
                    return Err(RealPolynomialSolveError::UndeclaredVariable(
                        variable.name().to_owned(),
                    ));
                }
            }
        }
        if variables.len() > limits.groebner.max_variables {
            return Err(GroebnerBasisError::ResourceLimit {
                resource: crate::math::GroebnerResource::Variables,
                limit: u64::try_from(limits.groebner.max_variables).unwrap_or(u64::MAX),
            }
            .into());
        }

        let basis =
            GroebnerBasis::compute_with_limits(generators.iter().cloned(), limits.groebner)?;
        let unit_ideal = basis.is_unit_ideal();
        if unit_ideal {
            return Ok(Self {
                variables: variables.to_vec(),
                solutions: Vec::new(),
                unit_ideal: true,
            });
        }

        let mut ordered_variables = variables.to_vec();
        ordered_variables.sort_unstable();
        if !basis.is_zero_dimensional(&ordered_variables) {
            return Err(RealPolynomialSolveError::NonZeroDimensional);
        }

        let mut context = SolveContext {
            limits,
            branches: WorkGuard::with_limit(Some(limits.max_branches)),
            solutions: Vec::new(),
        };
        enumerate_tuples(generators, &basis, &ordered_variables, &mut context)?;
        let positions = ordered_variables
            .iter()
            .enumerate()
            .map(|(index, variable)| (variable, index))
            .collect::<std::collections::BTreeMap<_, _>>();
        let solutions = context
            .solutions
            .into_iter()
            .map(|solution| {
                variables
                    .iter()
                    .map(|variable| solution[positions[variable]].clone())
                    .collect()
            })
            .collect();
        Ok(Self {
            variables: variables.to_vec(),
            solutions,
            unit_ideal: false,
        })
    }

    pub(in crate::math::solving) fn solve(
        generators: &[Polynomial],
        variables: &[Symbol],
    ) -> Result<Self, RealPolynomialSolveError> {
        Self::solve_with_limits(generators, variables, RealPolynomialSolverLimits::default())
    }

    /// Returns variables in the caller's declared order.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Returns the complete, distinct real tuples in deterministic branch order.
    pub fn solutions(&self) -> &[Vec<RealAlgebraic>] {
        &self.solutions
    }

    /// Returns whether the generators form the unit ideal.
    ///
    /// An empty set with this flag false means a proper zero-dimensional ideal
    /// has no real solutions.
    pub fn is_unit_ideal(&self) -> bool {
        self.unit_ideal
    }
}

struct SolveContext {
    limits: RealPolynomialSolverLimits,
    branches: WorkGuard,
    solutions: Vec<Vec<RealAlgebraic>>,
}

impl SolveContext {
    fn visit_branch(&mut self) -> Result<(), RealPolynomialSolveError> {
        self.branches.tick().map_err(|error| {
            error.into_error(|limit| {
                solve_limit_error(RealPolynomialSolverResource::Branches, limit)
            })
        })
    }
}

fn enumerate_tuples(
    generators: &[Polynomial],
    basis: &GroebnerBasis,
    variables: &[Symbol],
    context: &mut SolveContext,
) -> Result<(), RealPolynomialSolveError> {
    let mut assignment = vec![None; variables.len()];
    let mut levels = Vec::new();
    loop {
        crate::check_cancelled()?;
        if levels.len() == variables.len() {
            verify_tuple(generators, variables, &assignment, context)?;
        } else {
            let index = variables.len() - 1 - levels.len();
            let roots = coordinate_roots(
                basis,
                variables,
                index,
                &assignment,
                context.limits.algebraic,
            )?;
            levels.push(roots.into_iter());
        }
        loop {
            let index = variables.len() - levels.len();
            let Some(roots) = levels.last_mut() else {
                return Ok(());
            };
            if let Some(root) = roots.next() {
                context.visit_branch()?;
                assignment[index] = Some(root);
                break;
            }
            assignment[index] = None;
            levels.pop();
        }
    }
}

fn verify_tuple(
    generators: &[Polynomial],
    variables: &[Symbol],
    assignment: &[Option<RealAlgebraic>],
    context: &mut SolveContext,
) -> Result<(), RealPolynomialSolveError> {
    for generator in generators {
        let value = evaluate_polynomial(
            generator,
            variables,
            assignment,
            None,
            context.limits.algebraic,
        )?;
        if !value.is_zero() {
            return Ok(());
        }
    }
    if context.solutions.len() >= context.limits.max_solutions {
        return Err(solve_limit_error(
            RealPolynomialSolverResource::Solutions,
            context.limits.max_solutions,
        ));
    }
    let tuple = assignment
        .iter()
        .cloned()
        .collect::<Option<Vec<_>>>()
        .ok_or(RealPolynomialSolveError::InvariantViolation(
            "triangular back-substitution left a coordinate unset",
        ))?;
    context.solutions.push(tuple);
    Ok(())
}

fn coordinate_roots(
    basis: &GroebnerBasis,
    variables: &[Symbol],
    index: usize,
    assignment: &[Option<RealAlgebraic>],
    limits: RealAlgebraicLimits,
) -> Result<Vec<RealAlgebraic>, RealPolynomialSolveError> {
    let variable = &variables[index];
    if let Some((polynomial, coefficient)) = find_linear_relation(basis, variables, index) {
        let remainder =
            evaluate_polynomial(polynomial, variables, assignment, Some(variable), limits)?;
        let value =
            remainder.scale_rational_with_limits(&(-BigRational::one() / coefficient), limits)?;
        return Ok(vec![value]);
    }

    let eliminant = basis
        .univariate_eliminant(variable)
        .filter(|polynomial| polynomial_degree(polynomial, variable) > 0)
        .ok_or_else(|| RealPolynomialSolveError::UnsupportedAlgebraicExtension {
            variable: variable.name().to_owned(),
        })?;
    coordinate_eliminant_roots(eliminant, limits)
}

/// Isolate before splitting so the original degree, root budgets and global branch
/// order still apply. A reducible modulus would introduce unrelated conjugates into
/// every subsequent power and sum during triangular back-substitution.
fn coordinate_eliminant_roots(
    eliminant: &Polynomial,
    limits: RealAlgebraicLimits,
) -> Result<Vec<RealAlgebraic>, RealPolynomialSolveError> {
    let mut roots = real_roots_with_limits(eliminant, limits)?;
    let Some(first) = roots.first() else {
        return Ok(roots);
    };
    let distinct = first.defining_polynomial();
    if first.exact_rational().is_some() {
        return Ok(roots);
    }
    let bounds = FactorizationLimits::unbounded()
        .with_max_degree(limits.max_degree)
        .with_max_coefficient_bits(limits.max_coefficient_bits);
    let factors = match factor_univariate_polynomial_with_limits(distinct, bounds) {
        Ok(FactorizationOutcome::Complete(result)) => result,
        Ok(FactorizationOutcome::ResourceExhausted(bound)) => {
            return Err(RealPolynomialSolveError::ResourceLimit {
                resource: RealPolynomialSolverResource::Factorization(bound.resource),
                limit: bound.limit,
            });
        }
        Ok(_) => {
            return Err(RealPolynomialSolveError::InvariantViolation(
                "expected a nonzero univariate coordinate eliminant",
            ));
        }
        Err(FactorizationError::Cancelled(reason)) => return Err(reason.into()),
        Err(error) => return Err(error.into()),
    };
    if factors.factors().len() == 1 {
        return Ok(roots);
    }
    for factor in factors.factors() {
        crate::check_cancelled()?;
        for root in real_roots_with_limits(factor.polynomial(), limits)? {
            place_factor_root(&mut roots, root, limits)?;
        }
    }
    Ok(roots)
}

/// The original brackets are disjoint. Replacing one by a nested bracket preserves
/// that order, even when distinct irreducible factors have interleaved roots.
fn place_factor_root(
    roots: &mut [RealAlgebraic],
    mut root: RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<(), RealAlgebraicError> {
    let mut refinements = WorkGuard::with_limit(Some(limits.max_refinements));
    loop {
        let interval = root.isolating_interval();
        let index = roots.partition_point(|r| r.isolating_interval().upper() <= interval.lower());
        let slot = roots
            .get_mut(index)
            .ok_or(RealAlgebraicError::InvariantViolation(
                "coordinate factor root is outside the eliminant brackets",
            ))?;
        let bracket = slot.isolating_interval();
        if bracket.lower() <= interval.lower() && interval.upper() <= bracket.upper() {
            *slot = root;
            return Ok(());
        }
        refinements.tick().map_err(|error| {
            error.into_error(|limit| RealAlgebraicError::ResourceLimit {
                resource: RealAlgebraicResource::Refinements,
                limit: u64::try_from(limit).unwrap_or(u64::MAX),
            })
        })?;
        root.refine_with_limits(limits)?;
    }
}

fn find_linear_relation<'a>(
    basis: &'a GroebnerBasis,
    variables: &[Symbol],
    index: usize,
) -> Option<(&'a Polynomial, BigRational)> {
    basis.find_map_polynomial(|polynomial| {
        let mut coefficient = None;
        for (exponents, value) in polynomial.terms() {
            let mut current = 0;
            let mut has_other = false;
            for (symbol, exponent) in polynomial.variables().iter().zip(exponents) {
                let position = variables.binary_search(symbol).ok()?;
                if position < index && *exponent != 0 {
                    return None;
                }
                if position == index {
                    current = *exponent;
                } else if *exponent != 0 {
                    has_other = true;
                }
            }
            match current {
                0 => {}
                1 if !has_other => {
                    if coefficient.replace(value.clone()).is_some() {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        coefficient
            .filter(|value| !value.is_zero())
            .map(|value| (polynomial, value))
    })
}

fn evaluate_polynomial(
    polynomial: &Polynomial,
    variables: &[Symbol],
    assignment: &[Option<RealAlgebraic>],
    omit_linear: Option<&Symbol>,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RealPolynomialSolveError> {
    let omitted =
        omit_linear.and_then(|symbol| polynomial.variables().iter().position(|v| v == symbol));
    let mut sum: Option<RealAlgebraic> = None;
    for (exponents, coefficient) in polynomial.terms() {
        crate::check_cancelled()?;
        if omitted.is_some_and(|position| exponents[position] != 0) {
            continue;
        }
        let term = evaluate_monomial(
            polynomial,
            exponents,
            coefficient,
            variables,
            assignment,
            limits,
        )?;
        sum = Some(match sum {
            Some(previous) => match (previous.exact_rational(), term.exact_rational()) {
                (Some(a), Some(b)) => RealAlgebraic::from_rational_with_limits(a + b, limits)?,
                _ => previous.add_with_limits(&term, limits)?,
            },
            None => term,
        });
    }
    match sum {
        Some(value) => Ok(value),
        None => Ok(RealAlgebraic::from_rational_with_limits(
            BigRational::zero(),
            limits,
        )?),
    }
}

fn evaluate_monomial(
    polynomial: &Polynomial,
    exponents: &[u32],
    coefficient: &BigRational,
    variables: &[Symbol],
    assignment: &[Option<RealAlgebraic>],
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RealPolynomialSolveError> {
    let mut result: Option<RealAlgebraic> = None;
    for (symbol, exponent) in polynomial.variables().iter().zip(exponents) {
        if *exponent == 0 {
            continue;
        }
        let index = variables.binary_search(symbol).map_err(|_| {
            RealPolynomialSolveError::InvariantViolation("polynomial variable disappeared")
        })?;
        let value =
            assignment[index]
                .as_ref()
                .ok_or(RealPolynomialSolveError::InvariantViolation(
                    "remainder depends on a variable not yet assigned",
                ))?;
        let power = if *exponent == 1 {
            value.clone()
        } else {
            value.pow_integer_with_limits(i64::from(*exponent), limits)?
        };
        result = Some(match result {
            Some(previous) => match (previous.exact_rational(), power.exact_rational()) {
                (Some(a), _) => power.scale_rational_with_limits(&a, limits)?,
                (_, Some(b)) => previous.scale_rational_with_limits(&b, limits)?,
                _ => previous.multiply_with_limits(&power, limits)?,
            },
            None => power,
        });
    }
    match result {
        Some(value) => Ok(value.scale_rational_with_limits(coefficient, limits)?),
        None => Ok(RealAlgebraic::from_rational_with_limits(
            coefficient.clone(),
            limits,
        )?),
    }
}

fn polynomial_degree(polynomial: &Polynomial, variable: &Symbol) -> u32 {
    let Some(index) = polynomial
        .variables()
        .iter()
        .position(|symbol| symbol == variable)
    else {
        return 0;
    };
    polynomial
        .terms()
        .map(|(exponents, _)| exponents[index])
        .max()
        .unwrap_or(0)
}

fn solve_limit_error(
    resource: RealPolynomialSolverResource,
    limit: usize,
) -> RealPolynomialSolveError {
    RealPolynomialSolveError::ResourceLimit {
        resource,
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic_branches_keep_the_closed_real_domain_of_the_unit_circle() {
        use std::collections::HashMap;
        let x = Expr::symbol("x");
        let polynomial = Polynomial::from_expr(&Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::pow(Expr::symbol("y"), 2).unwrap(),
            Expr::integer(-1),
        ]))
        .unwrap();
        let branches = real_quadratic_branches(&polynomial, &Symbol::new("y"))
            .unwrap()
            .unwrap();
        assert_eq!(branches.len(), 2);
        for (branch, sign) in branches.iter().zip([1, -1]) {
            let at = |n| crate::substitute(branch, &HashMap::from([(x.clone(), Expr::integer(n))]));
            for (input, expected) in [(0, sign), (1, 0), (-1, 0)] {
                let value = at(input).unwrap();
                assert_eq!(value.without_conditions(), Expr::integer(expected));
                assert!(value.domain_conditions().iter().all(|guard| {
                    crate::Assumptions::default().decide_domain_condition(guard)
                        == crate::math::PredicateDecision::True
                }));
            }
            assert!(matches!(at(2), Err(ExprError::NegativeBaseEvenDenominator)));
        }
    }
    use crate::Expr;
    use std::cmp::Ordering;

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("test expression is a polynomial")
    }

    fn var(name: &str) -> Expr {
        Expr::symbol(name)
    }

    fn pow(name: &str, exponent: u32) -> Expr {
        Expr::pow(var(name), exponent).expect("nonnegative exponent")
    }

    fn sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
        Expr::add(terms)
    }

    #[test]
    fn solves_triangular_system_with_irrational_back_substitution() {
        let x = var("x");
        let y = var("y");
        let y_squared_minus_two = polynomial(sum([pow("y", 2), Expr::integer(-2)]));
        let x_minus_y_minus_one = polynomial(sum([
            x,
            Expr::mul([Expr::integer(-1), y]),
            Expr::integer(-1),
        ]));
        let solutions = RealPolynomialSolutionSet::solve(
            &[y_squared_minus_two, x_minus_y_minus_one],
            &[Symbol::new("x"), Symbol::new("y")],
        )
        .expect("linear triangular back-substitution is supported");
        assert_eq!(solutions.solutions().len(), 2);
        let sqrt_two = solutions.solutions()[0][1].clone();
        assert_eq!(
            sqrt_two.compare(&solutions.solutions()[1][1]).unwrap(),
            Ordering::Less
        );
        let one = RealAlgebraic::from_rational(BigRational::one()).unwrap();
        let two = RealAlgebraic::from_rational(BigRational::from_integer(2.into())).unwrap();
        for tuple in solutions.solutions() {
            tuple[0].verify_certificate().unwrap();
            tuple[1].verify_certificate().unwrap();
            assert!(tuple[1].add(&one).unwrap().equals(&tuple[0]).unwrap());
            assert!(tuple[1].multiply(&tuple[1]).unwrap().equals(&two).unwrap());
        }
    }

    #[test]
    fn reducible_eliminants_keep_ordered_separate_certificates_and_degree_limits() {
        let y2 = pow("y", 2);
        let equations = [
            polynomial(var("x") - var("y")),
            polynomial((&y2 - 1) * (y2 - 2)),
        ];
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let defaults = RealPolynomialSolverLimits::default();
        let solve = |degree| {
            RealPolynomialSolutionSet::solve_with_limits(
                &equations,
                &variables,
                defaults.with_algebraic(defaults.algebraic.with_max_degree(degree)),
            )
        };
        assert!(matches!(
            solve(3),
            Err(RealPolynomialSolveError::RealAlgebraic(
                RealAlgebraicError::ResourceLimit {
                    resource: RealAlgebraicResource::Degree,
                    limit: 3,
                }
            ))
        ));
        let roots = solve(4).unwrap();
        let rows = roots.solutions();
        assert_eq!(rows.len(), 4);
        for pair in rows.windows(2) {
            assert!(
                pair[0][1].isolating_interval().upper() <= pair[1][1].isolating_interval().lower()
            );
        }
        let quadratic = polynomial(pow("y", 2) - 2);
        for (row, rational) in rows.iter().zip([None, Some(-1), Some(1), None]) {
            let y = &row[1];
            y.verify_certificate().unwrap();
            assert!(row[0].equals(y).unwrap());
            if let Some(value) = rational {
                assert_eq!(
                    y.exact_rational(),
                    Some(BigRational::from_integer(value.into()))
                );
            } else {
                assert_eq!(y.defining_polynomial(), &quadratic);
            }
        }
    }

    #[test]
    fn supports_independent_univariate_eliminants_and_no_real_solutions() {
        let x_squared_minus_one = polynomial(sum([pow("x", 2), Expr::integer(-1)]));
        let y_squared_minus_two = polynomial(sum([pow("y", 2), Expr::integer(-2)]));
        let solutions = RealPolynomialSolutionSet::solve(
            &[x_squared_minus_one, y_squared_minus_two],
            &[Symbol::new("x"), Symbol::new("y")],
        )
        .expect("separate rational eliminants need no extension");
        assert_eq!(solutions.solutions().len(), 4);

        let no_real_roots = polynomial(sum([pow("x", 2), Expr::integer(1)]));
        let empty = RealPolynomialSolutionSet::solve(&[no_real_roots], &[Symbol::new("x")])
            .expect("a proper zero-dimensional ideal may have no real points");
        assert!(empty.solutions().is_empty());
        assert!(!empty.is_unit_ideal());

        let x = var("x");
        let one_minus_x = polynomial(sum([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), x.clone()]),
        ]));
        let unit =
            RealPolynomialSolutionSet::solve(&[polynomial(x), one_minus_x], &[Symbol::new("x")])
                .unwrap();
        assert!(unit.solutions().is_empty());
        assert!(unit.is_unit_ideal());
    }

    #[test]
    fn reports_unsupported_extensions_and_positive_dimension() {
        let x_squared_minus_y =
            polynomial(sum([pow("x", 2), Expr::mul([Expr::integer(-1), var("y")])]));
        let y_squared_minus_two = polynomial(sum([pow("y", 2), Expr::integer(-2)]));
        let error = RealPolynomialSolutionSet::solve(
            &[x_squared_minus_y, y_squared_minus_two],
            &[Symbol::new("x"), Symbol::new("y")],
        )
        .expect_err("nonlinear algebraic back-substitution is explicitly unsupported");
        assert!(matches!(
            error,
            RealPolynomialSolveError::UnsupportedAlgebraicExtension { .. }
        ));

        let line = polynomial(sum([var("x"), Expr::mul([Expr::integer(-1), var("y")])]));
        assert_eq!(
            RealPolynomialSolutionSet::solve(&[line], &[Symbol::new("x"), Symbol::new("y")])
                .unwrap_err(),
            RealPolynomialSolveError::NonZeroDimensional,
        );
    }

    #[test]
    fn branch_and_solution_limits_never_return_partial_sets() {
        let x_squared_minus_two = polynomial(sum([pow("x", 2), Expr::integer(-2)]));
        let branch_limited = RealPolynomialSolverLimits {
            max_branches: 1,
            ..RealPolynomialSolverLimits::default()
        };
        assert!(matches!(
            RealPolynomialSolutionSet::solve_with_limits(
                std::slice::from_ref(&x_squared_minus_two),
                &[Symbol::new("x")],
                branch_limited,
            ),
            Err(RealPolynomialSolveError::ResourceLimit {
                resource: RealPolynomialSolverResource::Branches,
                ..
            })
        ));

        let solution_limited = RealPolynomialSolverLimits {
            max_solutions: 1,
            ..RealPolynomialSolverLimits::default()
        };
        assert!(matches!(
            RealPolynomialSolutionSet::solve_with_limits(
                &[x_squared_minus_two],
                &[Symbol::new("x")],
                solution_limited,
            ),
            Err(RealPolynomialSolveError::ResourceLimit {
                resource: RealPolynomialSolverResource::Solutions,
                ..
            })
        ));
    }
}
