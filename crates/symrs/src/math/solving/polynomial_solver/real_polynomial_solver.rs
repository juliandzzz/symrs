//! Exact real solutions for polynomial graphs and triangular finite systems.

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{PolynomialUtilityOutcome, coefficient_in_variable};
use thiserror::Error;

use crate::math::{
    GroebnerBasis, GroebnerBasisError, GroebnerLimits, RealAlgebraic, RealAlgebraicError,
    RealAlgebraicLimits, real_roots_with_limits,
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

/// Finite work limits for exact real polynomial-system solving.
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
        Self {
            groebner: GroebnerLimits::default(),
            algebraic: RealAlgebraicLimits::default(),
            max_solutions: 10_000,
            max_branches: 100_000,
        }
    }
}

/// A finite branch or solution-set bound reached by the real solver.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum RealPolynomialSolverResource {
    /// More candidate partial tuples were required than allowed.
    #[error("candidate branch count")]
    Branches,
    /// More verified real solution tuples were found than allowed.
    #[error("solution count")]
    Solutions,
}

/// Errors from exact real polynomial-system solving.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum RealPolynomialSolveError {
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

/// Solves a zero-dimensional real polynomial system in the supported triangular class.
///
/// The lexicographic Gröbner basis must provide, for each variable in reverse
/// name order, either a univariate rational eliminant or a relation with a
/// nonzero rational coefficient on that variable and a polynomial remainder
/// in later variables. All returned tuples are verified against the original
/// generators. Unsupported algebraic extensions and resource exhaustion are
/// errors, never partial solution sets.
pub fn solve_real_polynomial_system(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<RealPolynomialSolutionSet, RealPolynomialSolveError> {
    solve_real_polynomial_system_with_limits(
        generators,
        variables,
        RealPolynomialSolverLimits::default(),
    )
}

/// Solves a system using caller-selected finite limits.
pub fn solve_real_polynomial_system_with_limits(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: RealPolynomialSolverLimits,
) -> Result<RealPolynomialSolutionSet, RealPolynomialSolveError> {
    for (index, variable) in variables.iter().enumerate() {
        if variables[..index].contains(variable) {
            return Err(RealPolynomialSolveError::DuplicateVariable(
                variable.name().to_owned(),
            ));
        }
    }
    for generator in generators {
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

    let basis = GroebnerBasis::compute_with_limits(generators.iter().cloned(), limits.groebner)?;
    let unit_ideal = basis.is_unit_ideal();
    if unit_ideal {
        return Ok(RealPolynomialSolutionSet {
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
        branches: 0,
        solutions: Vec::new(),
    };
    let mut assignment = vec![None; ordered_variables.len()];
    enumerate_tuples(
        generators,
        &basis,
        &ordered_variables,
        ordered_variables.len(),
        &mut assignment,
        &mut context,
    )?;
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
    Ok(RealPolynomialSolutionSet {
        variables: variables.to_vec(),
        solutions,
        unit_ideal: false,
    })
}

struct SolveContext {
    limits: RealPolynomialSolverLimits,
    branches: usize,
    solutions: Vec<Vec<RealAlgebraic>>,
}

impl SolveContext {
    fn visit_branch(&mut self) -> Result<(), RealPolynomialSolveError> {
        self.branches = self.branches.checked_add(1).ok_or_else(|| {
            solve_limit_error(
                RealPolynomialSolverResource::Branches,
                self.limits.max_branches,
            )
        })?;
        if self.branches > self.limits.max_branches {
            return Err(solve_limit_error(
                RealPolynomialSolverResource::Branches,
                self.limits.max_branches,
            ));
        }
        Ok(())
    }
}

fn enumerate_tuples(
    generators: &[Polynomial],
    basis: &GroebnerBasis,
    variables: &[Symbol],
    remaining: usize,
    assignment: &mut [Option<RealAlgebraic>],
    context: &mut SolveContext,
) -> Result<(), RealPolynomialSolveError> {
    if remaining == 0 {
        let tuple = assignment
            .iter()
            .map(|value| {
                value
                    .clone()
                    .ok_or(RealPolynomialSolveError::InvariantViolation(
                        "triangular back-substitution left a coordinate unset",
                    ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut valid = true;
        for generator in generators {
            let value =
                evaluate_polynomial(generator, variables, &tuple, context.limits.algebraic)?;
            if !value.is_zero() {
                valid = false;
                break;
            }
        }
        if valid {
            if context.solutions.len() >= context.limits.max_solutions {
                return Err(solve_limit_error(
                    RealPolynomialSolverResource::Solutions,
                    context.limits.max_solutions,
                ));
            }
            context.solutions.push(tuple);
        }
        return Ok(());
    }

    let index = remaining - 1;
    let variable = &variables[index];
    if let Some((polynomial, coefficient)) = find_linear_relation(basis, variables, index) {
        let remainder = evaluate_relation_remainder(
            polynomial,
            variables,
            assignment,
            index,
            context.limits.algebraic,
        )?;
        let value = remainder.scale_rational_with_limits(
            &(-BigRational::one() / coefficient),
            context.limits.algebraic,
        )?;
        context.visit_branch()?;
        assignment[index] = Some(value);
        let result = enumerate_tuples(generators, basis, variables, index, assignment, context);
        assignment[index] = None;
        return result;
    }

    let eliminant = basis
        .univariate_eliminant(variable)
        .filter(|polynomial| polynomial_degree(polynomial, variable) > 0)
        .ok_or_else(|| RealPolynomialSolveError::UnsupportedAlgebraicExtension {
            variable: variable.name().to_owned(),
        })?;
    let roots = real_roots_with_limits(eliminant, context.limits.algebraic)?;
    for root in roots {
        context.visit_branch()?;
        assignment[index] = Some(root);
        let result = enumerate_tuples(generators, basis, variables, index, assignment, context);
        assignment[index] = None;
        result?;
    }
    Ok(())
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

fn evaluate_relation_remainder(
    polynomial: &Polynomial,
    variables: &[Symbol],
    assignment: &[Option<RealAlgebraic>],
    index: usize,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RealPolynomialSolveError> {
    let mut sum: Option<RealAlgebraic> = None;
    for (exponents, coefficient) in polynomial.terms() {
        let mut uses_current = false;
        for (symbol, exponent) in polynomial.variables().iter().zip(exponents) {
            if variables.binary_search(symbol).ok() == Some(index) && *exponent != 0 {
                uses_current = true;
                break;
            }
        }
        if uses_current {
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
            Some(previous) => previous.add_with_limits(&term, limits)?,
            None => term,
        });
    }
    sum.map(Ok).unwrap_or_else(|| {
        Ok(RealAlgebraic::from_rational_with_limits(
            BigRational::zero(),
            limits,
        )?)
    })
}

fn evaluate_polynomial(
    polynomial: &Polynomial,
    variables: &[Symbol],
    assignment: &[RealAlgebraic],
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RealPolynomialSolveError> {
    let mut sum: Option<RealAlgebraic> = None;
    for (exponents, coefficient) in polynomial.terms() {
        let assigned = assignment.iter().cloned().map(Some).collect::<Vec<_>>();
        let term = evaluate_monomial(
            polynomial,
            exponents,
            coefficient,
            variables,
            &assigned,
            limits,
        )?;
        sum = Some(match sum {
            Some(previous) => previous.add_with_limits(&term, limits)?,
            None => term,
        });
    }
    sum.map(Ok).unwrap_or_else(|| {
        Ok(RealAlgebraic::from_rational_with_limits(
            BigRational::zero(),
            limits,
        )?)
    })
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
        let power = algebraic_power(value, *exponent, limits)?;
        result = Some(match result {
            Some(previous) => previous.multiply_with_limits(&power, limits)?,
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

fn algebraic_power(
    value: &RealAlgebraic,
    mut exponent: u32,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, RealPolynomialSolveError> {
    if exponent == 1 {
        return Ok(value.clone());
    }
    let mut result: Option<RealAlgebraic> = None;
    let mut factor = value.clone();
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = Some(match result {
                Some(previous) => previous.multiply_with_limits(&factor, limits)?,
                None => factor.clone(),
            });
        }
        exponent >>= 1;
        if exponent > 0 {
            factor = factor.multiply_with_limits(&factor, limits)?;
        }
    }
    result.ok_or(RealPolynomialSolveError::InvariantViolation(
        "positive exponent produced no algebraic power",
    ))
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
                        == crate::PredicateDecision::True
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
        let solutions = solve_real_polynomial_system(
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
    fn supports_independent_univariate_eliminants_and_no_real_solutions() {
        let x_squared_minus_one = polynomial(sum([pow("x", 2), Expr::integer(-1)]));
        let y_squared_minus_two = polynomial(sum([pow("y", 2), Expr::integer(-2)]));
        let solutions = solve_real_polynomial_system(
            &[x_squared_minus_one, y_squared_minus_two],
            &[Symbol::new("x"), Symbol::new("y")],
        )
        .expect("separate rational eliminants need no extension");
        assert_eq!(solutions.solutions().len(), 4);

        let no_real_roots = polynomial(sum([pow("x", 2), Expr::integer(1)]));
        let empty = solve_real_polynomial_system(&[no_real_roots], &[Symbol::new("x")])
            .expect("a proper zero-dimensional ideal may have no real points");
        assert!(empty.solutions().is_empty());
        assert!(!empty.is_unit_ideal());

        let x = var("x");
        let one_minus_x = polynomial(sum([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), x.clone()]),
        ]));
        let unit = solve_real_polynomial_system(&[polynomial(x), one_minus_x], &[Symbol::new("x")])
            .unwrap();
        assert!(unit.solutions().is_empty());
        assert!(unit.is_unit_ideal());
    }

    #[test]
    fn reports_unsupported_extensions_and_positive_dimension() {
        let x_squared_minus_y =
            polynomial(sum([pow("x", 2), Expr::mul([Expr::integer(-1), var("y")])]));
        let y_squared_minus_two = polynomial(sum([pow("y", 2), Expr::integer(-2)]));
        let error = solve_real_polynomial_system(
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
            solve_real_polynomial_system(&[line], &[Symbol::new("x"), Symbol::new("y")])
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
            solve_real_polynomial_system_with_limits(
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
            solve_real_polynomial_system_with_limits(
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
