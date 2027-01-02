//! Depth-first rational fibers of triangular systems and reduced lex bases.

use std::{
    borrow::Cow,
    collections::{BTreeMap, btree_map::Entry},
    time::Instant,
};

use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::GroebnerBasis;
use crate::polynomial::Monomial;
use crate::{Polynomial, Symbol};

use super::context::{SolverContext, solver_limit_error};
use super::rational_roots::{rational_power, rational_roots};
use super::triangular::{Pivot, polynomial_order};
use super::{PolynomialSolveError, PolynomialSolverResource};

fn compute_basis(
    generators: impl IntoIterator<Item = Polynomial>,
    context: &mut SolverContext,
) -> Result<GroebnerBasis, PolynomialSolveError> {
    let start = Instant::now();
    let (basis, stats) = GroebnerBasis::compute_with_stats(generators, context.limits.groebner)?;
    context.record_basis(&stats, start.elapsed());
    Ok(basis)
}

pub(super) fn solve_fibers(
    generators: &[Polynomial],
    variables: &[Symbol],
    context: &mut SolverContext,
) -> Result<Option<Vec<Vec<BigRational>>>, PolynomialSolveError> {
    let chain = polynomial_order(generators, variables)?;
    let mut current = if let Some(pivots) = chain.as_deref() {
        for polynomial in generators {
            context.check_terms(polynomial.term_count())?;
            for (_, coefficient) in polynomial.terms() {
                context.check_rational(coefficient)?;
            }
        }
        Fiber::Chain(pivots)
    } else {
        let basis = compute_basis(generators.iter().cloned(), context)?;
        if basis.is_unit_ideal() {
            return Ok(None);
        }
        Fiber::Lex(basis)
    };
    let mut solutions = Vec::new();
    let mut assignment = vec![BigRational::zero(); variables.len()];
    let mut levels = Vec::new();
    loop {
        context.visit_fiber()?;
        let depth = levels.len();
        if !current.is_empty() {
            if depth == variables.len() {
                if solutions.len() == context.limits.max_solutions {
                    return Err(solver_limit_error(
                        PolynomialSolverResource::Solutions,
                        context.limits.max_solutions,
                    ));
                }
                solutions.push(assignment.clone());
            } else {
                let (column, roots) =
                    current.roots(generators, variables, depth, &assignment, context)?;
                levels.push((current, column, roots.into_iter(), None::<Instant>));
            }
        }

        loop {
            let Some((fiber, column, roots, started)) = levels.last_mut() else {
                return Ok(Some(solutions));
            };
            if let Some(start) = started.take() {
                context.finish_specialization(start);
            }
            if let Some(root) = roots.next() {
                *started = Some(context.begin_specialization()?);
                current = fiber.specialize(&variables[*column], &root, context)?;
                assignment[*column] = root;
                break;
            }
            levels.pop();
        }
    }
}

enum Fiber<'a> {
    Lex(GroebnerBasis),
    Chain(&'a [Pivot]),
}

impl<'a> Fiber<'a> {
    fn is_empty(&self) -> bool {
        matches!(self, Self::Lex(basis) if basis.is_unit_ideal())
    }

    fn roots(
        &self,
        generators: &[Polynomial],
        variables: &[Symbol],
        depth: usize,
        assignment: &[BigRational],
        context: &mut SolverContext,
    ) -> Result<(usize, Vec<BigRational>), PolynomialSolveError> {
        let (column, eliminant) = match self {
            Self::Lex(basis) => {
                let remaining = &variables[..variables.len() - depth];
                if !basis.is_zero_dimensional(remaining) {
                    return Err(PolynomialSolveError::NonZeroDimensional);
                }
                let column = remaining.len() - 1;
                let eliminant = basis.univariate_eliminant(&variables[column]).ok_or(
                    PolynomialSolveError::InvariantViolation(
                        "zero-dimensional lex basis lacks a univariate eliminant",
                    ),
                )?;
                (column, Cow::Borrowed(eliminant))
            }
            Self::Chain(pivots) => {
                let pivot = &pivots[0];
                let eliminant = specialize_at(
                    &generators[pivot.row],
                    variables,
                    assignment,
                    Some(&variables[pivot.column]),
                    context,
                )?;
                (pivot.column, eliminant)
            }
        };
        let start = Instant::now();
        let roots = rational_roots(&eliminant, context)?;
        context.record_roots(roots.len(), start.elapsed());
        Ok((column, roots))
    }

    fn specialize(
        &self,
        variable: &Symbol,
        root: &BigRational,
        context: &mut SolverContext,
    ) -> Result<Self, PolynomialSolveError> {
        match self {
            Self::Lex(basis) => {
                let specialized = basis.map_polynomials(|polynomial| {
                    specialize_polynomial(polynomial, variable, root, context)
                })?;
                Ok(Self::Lex(compute_basis(specialized, context)?))
            }
            Self::Chain(pivots) => Ok(Self::Chain(&pivots[1..])),
        }
    }
}

fn specialize_at<'a>(
    polynomial: &'a Polynomial,
    variables: &[Symbol],
    values: &[BigRational],
    keep: Option<&Symbol>,
    context: &mut SolverContext,
) -> Result<Cow<'a, Polynomial>, PolynomialSolveError> {
    let mut row = Cow::Borrowed(polynomial);
    for symbol in polynomial.variables() {
        if keep != Some(symbol) {
            let index = variables.binary_search(symbol).expect("declared symbol");
            row = Cow::Owned(specialize_polynomial(
                &row,
                symbol,
                &values[index],
                context,
            )?);
        }
    }
    Ok(row)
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
        let monomial = Monomial(exponents.into_boxed_slice());
        match terms.entry(monomial) {
            Entry::Vacant(slot) => {
                slot.insert(coefficient);
                context.check_terms(terms.len())?;
            }
            Entry::Occupied(mut slot) => {
                *slot.get_mut() += coefficient;
                if slot.get().is_zero() {
                    slot.remove();
                } else {
                    context.check_rational(slot.get())?;
                }
            }
        }
    }
    Ok(Polynomial { variables, terms })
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
    Ok(specialize_at(polynomial, variables, solution, None, context)?.is_zero())
}
