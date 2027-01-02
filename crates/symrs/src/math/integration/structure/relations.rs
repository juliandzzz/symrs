//! A logarithm contributes its divisor; an exponential contributes the
//! additive coordinates of its argument. Both give sparse matrices over Q.

use std::collections::{BTreeSet, HashMap};

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};
use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationLimits, MultivariateFactorizationOutcome,
    factor_multivariate_polynomial_with_limits,
};
use symrs_algebra::{RationalFunction, SparseMatrixLimits, SparseRationalFunctionMatrix};
use symrs_core::check_cancelled;

use super::scale;
use crate::{Expr, ExprError, ExprView, Symbol, exp, ln};

#[derive(Default)]
struct Coordinates {
    entries: Vec<(Expr, Q)>,
    units: Vec<Expr>,
}

pub(super) fn logarithms(
    arguments: &BTreeSet<Expr>,
    variable: &Symbol,
    rules: &mut HashMap<Expr, Expr>,
) -> Result<(), ExprError> {
    let symbolic = arguments.iter().filter(|arg| arg.as_rational().is_none());
    if symbolic.clone().nth(1).is_none() {
        return Ok(());
    }
    let mut columns = Vec::new();
    for argument in symbolic {
        let mut column = Coordinates::default();
        column.divisor(argument, variable)?;
        columns.push((argument, column));
    }
    columns.sort_by_key(|(_, column)| (column.entries.len(), column.units.len()));
    for (target, expansion) in dependencies(&columns)? {
        // On the source domain log(a) = log|a|. The unit contribution
        // must survive even when every polynomial valuation cancels.
        let (arg, column) = &columns[target];
        let mut terms = column.units.clone();
        for (index, weight) in expansion {
            let (base, pivot) = &columns[index];
            terms.push(scale(&ln(*base), &weight));
            let correction = -weight;
            terms.extend(pivot.units.iter().map(|unit| scale(unit, &correction)));
        }
        rules.insert(ln(*arg), Expr::add(terms));
    }
    Ok(())
}

impl Coordinates {
    fn divisor(&mut self, argument: &Expr, variable: &Symbol) -> Result<(), ExprError> {
        // Keep explicit products and arbitrarily large integral powers factored.
        let mut pending = vec![(argument, Q::one())];
        while let Some((factor, weight)) = pending.pop() {
            check_cancelled().map_err(ExprError::Cancelled)?;
            match factor.view() {
                ExprView::Mul(factors) => {
                    pending.extend(factors.iter().map(|f| (f, weight.clone())));
                }
                ExprView::Pow { base, exponent } => pending.push((base, weight * exponent)),
                ExprView::Rational(unit) => self.unit(unit, &weight),
                ExprView::Add(_) if factor.contains_symbol(variable) => {
                    if let Some(parts) = factor_divisor(factor, &weight)? {
                        self.entries.extend(parts.entries);
                        self.units.extend(parts.units);
                    } else {
                        self.entries.push((factor.clone(), weight));
                    }
                }
                _ => self.entries.push((factor.clone(), weight)),
            }
        }
        Ok(())
    }

    fn unit(&mut self, unit: &Q, weight: &Q) {
        let magnitude = unit.abs();
        if !magnitude.is_one() {
            self.units.push(scale(
                &ln(Expr::from_normalized_rational(magnitude)),
                weight,
            ));
        }
    }
}

fn factor_divisor(factor: &Expr, weight: &Q) -> Result<Option<Coordinates>, ExprError> {
    let Ok(value) = RationalFunction::from_expr_algebraic(factor) else {
        check_cancelled().map_err(ExprError::Cancelled)?;
        return Ok(None);
    };
    let mut result = Coordinates::default();
    for (polynomial, power) in [
        (value.numerator(), weight.clone()),
        (value.denominator(), -weight),
    ] {
        let Ok(MultivariateFactorizationOutcome::Complete(parts)) =
            factor_multivariate_polynomial_with_limits(
                polynomial,
                MultivariateFactorizationLimits::unbounded(),
            )
        else {
            check_cancelled().map_err(ExprError::Cancelled)?;
            return Ok(None);
        };
        result.unit(parts.unit(), &power);
        for part in parts.factors() {
            result.entries.push((
                part.polynomial().to_expr(),
                &power * BigInt::from(part.multiplicity()),
            ));
        }
    }
    Ok(Some(result))
}

pub(super) fn exponentials(
    arguments: &BTreeSet<Expr>,
    rules: &mut HashMap<Expr, Expr>,
) -> Result<(), ExprError> {
    if arguments.len() < 2 {
        return Ok(());
    }
    let mut columns = Vec::new();
    for argument in arguments {
        let mut column = Coordinates::default();
        let mut pending = vec![(argument, Q::one())];
        while let Some((term, weight)) = pending.pop() {
            check_cancelled().map_err(ExprError::Cancelled)?;
            match term.view() {
                ExprView::Add(terms) => pending.extend(terms.iter().map(|t| (t, weight.clone()))),
                ExprView::Rational(q) => column.entries.push((Expr::integer(1), weight * q)),
                ExprView::Mul([first, tail @ ..]) if let Some(q) = first.as_rational() => {
                    if let [base] = tail {
                        pending.push((base, weight * q));
                    } else {
                        column
                            .entries
                            .push((Expr::mul(tail.iter().cloned()), weight * q));
                    }
                }
                _ => column.entries.push((term.clone(), weight)),
            }
        }
        columns.push((argument, column));
    }
    columns.sort_by_key(|(_, column)| column.entries.len());
    let relations = dependencies(&columns)?;
    // exp(a/d) is single-valued; exp(a)^(1/d) would choose a branch.
    let mut denominators = vec![BigInt::one(); columns.len()];
    for (_, coordinates) in &relations {
        for (index, weight) in coordinates {
            denominators[*index] = denominators[*index].lcm(weight.denom());
        }
    }
    let mut generators = Vec::new();
    for ((argument, _), denominator) in columns.iter().zip(&denominators) {
        let generator = if denominator.is_one() {
            exp(*argument)
        } else {
            let primitive = exp(scale(argument, &Q::new(BigInt::one(), denominator.clone())));
            rules.insert(
                exp(*argument),
                Expr::pow(primitive.clone(), denominator.clone())?,
            );
            primitive
        };
        generators.push(generator);
    }
    for (target, coordinates) in relations {
        let mut factors = Vec::new();
        for (index, weight) in coordinates {
            let power = weight.numer() * (&denominators[index] / weight.denom());
            factors.push(Expr::pow(generators[index].clone(), power)?);
        }
        rules.insert(exp(columns[target].0), Expr::mul(factors));
    }
    Ok(())
}

type Relation = (usize, Vec<(usize, Q)>);

fn dependencies(columns: &[(&Expr, Coordinates)]) -> Result<Vec<Relation>, ExprError> {
    let mut rows = HashMap::new();
    let mut entries = Vec::new();
    for (index, (_, column)) in columns.iter().enumerate() {
        for (atom, coefficient) in &column.entries {
            let next = rows.len();
            let row = *rows.entry(atom).or_insert(next);
            entries.push((
                row,
                index,
                RationalFunction::from_rational(coefficient.clone()),
            ));
        }
    }
    let limits = SparseMatrixLimits::unbounded();
    let basis = SparseRationalFunctionMatrix::from_triplets_with_limits(
        rows.len(),
        columns.len(),
        entries,
        limits,
    )
    .and_then(|matrix| matrix.nullspace_basis_with_limits(limits));
    let Ok(basis) = basis else {
        check_cancelled().map_err(ExprError::Cancelled)?;
        return Ok(Vec::new());
    };
    // Left-to-right elimination puts the free variable last in each relation.
    let mut vectors = vec![Vec::new(); basis.columns()];
    for (index, vector, entry) in basis.iter_nonzero() {
        let q = entry
            .as_rational()
            .expect("rational input has rational kernel");
        vectors[vector].push((index, q));
    }
    let mut relations = Vec::with_capacity(vectors.len());
    for mut terms in vectors {
        let (target, coefficient) = terms.pop().expect("nonzero kernel vector");
        debug_assert!(!coefficient.is_zero());
        for (_, weight) in &mut terms {
            *weight /= -&coefficient;
        }
        relations.push((target, terms));
    }
    Ok(relations)
}
