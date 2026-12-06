//! Recursive fiber solving over the reduced lexicographic basis.

use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::GroebnerBasis;
use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

use super::context::{SolverContext, bump, solver_limit_error};
use super::rational_roots::{rational_power, rational_roots};
use super::{PolynomialSolveError, PolynomialSolverResource};

pub(super) fn compute_basis(
    generators: impl IntoIterator<Item = Polynomial>,
    context: &mut SolverContext,
) -> Result<GroebnerBasis, PolynomialSolveError> {
    context.statistics.groebner_computations += 1;
    let start = Instant::now();
    let (basis, stats) = GroebnerBasis::compute_with_stats(generators, context.limits.groebner)?;
    context.statistics.groebner_time = context
        .statistics
        .groebner_time
        .saturating_add(start.elapsed());
    context.add_groebner_stats(&stats);
    Ok(basis)
}

pub(super) fn solve_fiber(
    basis: &GroebnerBasis,
    variables: &[Symbol],
    context: &mut SolverContext,
) -> Result<Vec<Vec<BigRational>>, PolynomialSolveError> {
    bump(
        &mut context.statistics.recursive_calls,
        context.limits.max_recursive_calls,
        PolynomialSolverResource::RecursiveCalls,
    )?;

    if basis.is_unit_ideal() {
        return Ok(Vec::new());
    }
    if !basis.is_zero_dimensional(variables) {
        return Err(PolynomialSolveError::NonZeroDimensional);
    }
    let Some(eliminated_variable) = variables.last() else {
        if context.limits.max_solutions == 0 {
            return Err(solver_limit_error(
                PolynomialSolverResource::Solutions,
                context.limits.max_solutions,
            ));
        }
        return Ok(vec![Vec::new()]);
    };

    let eliminant = basis.univariate_eliminant(eliminated_variable).ok_or(
        PolynomialSolveError::InvariantViolation(
            "zero-dimensional lex basis lacks a univariate eliminant",
        ),
    )?;
    let root_start = Instant::now();
    let roots = rational_roots(eliminant, context)?;
    context.statistics.rational_root_extraction_time = context
        .statistics
        .rational_root_extraction_time
        .saturating_add(root_start.elapsed());
    context.statistics.rational_roots_found += roots.len();

    let remaining_variables = &variables[..variables.len() - 1];
    let mut solutions = BTreeSet::new();
    for root in roots {
        bump(
            &mut context.statistics.specialization_branches,
            context.limits.max_specialization_branches,
            PolynomialSolverResource::SpecializationBranches,
        )?;
        let specialization_start = Instant::now();
        let specialized = basis.map_polynomials(|polynomial| {
            specialize_polynomial(polynomial, eliminated_variable, &root, context)
        })?;
        let specialized_basis = compute_basis(specialized, context)?;
        let tails = solve_fiber(&specialized_basis, remaining_variables, context)?;
        context.statistics.recursive_specialization_time = context
            .statistics
            .recursive_specialization_time
            .saturating_add(specialization_start.elapsed());

        for mut tail in tails {
            if tail.len() != remaining_variables.len() {
                return Err(PolynomialSolveError::InvariantViolation(
                    "specialized solution tuple has the wrong coordinate count",
                ));
            }
            tail.push(root.clone());
            solutions.insert(tail);
            if solutions.len() > context.limits.max_solutions {
                return Err(solver_limit_error(
                    PolynomialSolverResource::Solutions,
                    context.limits.max_solutions,
                ));
            }
        }
    }
    Ok(solutions.into_iter().collect())
}

fn specialize_polynomial(
    polynomial: &Polynomial,
    variable: &Symbol,
    value: &BigRational,
    context: &mut SolverContext,
) -> Result<Polynomial, PolynomialSolveError> {
    let Ok(position) = polynomial.variables().binary_search(variable) else {
        return Ok(polynomial.clone());
    };
    let variables = polynomial
        .variables()
        .iter()
        .enumerate()
        .filter_map(|(index, symbol)| (index != position).then_some(symbol.clone()))
        .collect::<Vec<_>>();
    let mut terms = BTreeMap::new();
    for (monomial, coefficient) in &polynomial.terms {
        let exponent = monomial.0[position];
        let power = if exponent == 0 {
            BigRational::one()
        } else {
            rational_power(value, exponent, context)?
        };
        let coefficient = coefficient * power;
        context.check_rational(&coefficient)?;
        if coefficient.is_zero() {
            continue;
        }
        let exponents = monomial
            .0
            .iter()
            .enumerate()
            .filter_map(|(index, exponent)| (index != position).then_some(*exponent))
            .collect::<Vec<_>>();
        add_term(
            &mut terms,
            Monomial(exponents.into_boxed_slice()),
            coefficient,
        );
        context.check_terms(terms.len())?;
        for coefficient in terms.values() {
            context.check_rational(coefficient)?;
        }
    }
    Ok(Polynomial { variables, terms })
}

fn add_term(
    terms: &mut BTreeMap<Monomial, BigRational>,
    monomial: Monomial,
    coefficient: BigRational,
) {
    let next = terms
        .get(&monomial)
        .cloned()
        .unwrap_or_else(BigRational::zero)
        + coefficient;
    if next.is_zero() {
        terms.remove(&monomial);
    } else {
        terms.insert(monomial, next);
    }
}

pub(super) fn vanishes_at(
    polynomial: &Polynomial,
    variables: &[Symbol],
    solution: &[BigRational],
    context: &mut SolverContext,
) -> Result<bool, PolynomialSolveError> {
    if variables.len() != solution.len() {
        return Err(PolynomialSolveError::InvariantViolation(
            "verification tuple has the wrong coordinate count",
        ));
    }
    let mut specialized = polynomial.clone();
    for (variable, value) in variables.iter().zip(solution) {
        specialized = specialize_polynomial(&specialized, variable, value, context)?;
    }
    Ok(specialized.is_zero())
}
