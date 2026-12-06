//! Symbolic Jacobian rank in characteristic zero.

use std::collections::BTreeSet;

use num_bigint::BigInt;
use symrs_algebra::Polynomial;
use symrs_core::{Expr, Symbol};

use super::{ExactWork, polynomial_error};
use crate::{TcsError, TcsLimits};

/// A full-rank Jacobian minor of maximal size.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JacobianRankCertificate {
    /// Indices into the input polynomial list, in minor row order.
    pub polynomial_indices: Vec<usize>,
    /// Variables with respect to which the minor columns are differentiated.
    pub variables: Vec<Symbol>,
}

impl JacobianRankCertificate {
    /// Claimed transcendence degree of the input polynomials over Q.
    pub fn rank(&self) -> usize {
        self.polynomial_indices.len()
    }

    /// Checks the indicated minor and that the full Jacobian has no larger rank.
    pub fn verify(&self, polynomials: &[Polynomial], limits: TcsLimits) -> Result<bool, TcsError> {
        let mut work = ExactWork::new(limits);
        let rank = self.rank();
        if self.variables.len() != rank || rank > polynomials.len() {
            return Ok(false);
        }
        work.charge(&[rank, 2])?;
        let variables = variable_union(polynomials, &mut work)?;
        if self
            .polynomial_indices
            .iter()
            .any(|&i| i >= polynomials.len())
            || self
                .variables
                .iter()
                .any(|v| variables.binary_search(v).is_err())
        {
            return Ok(false);
        }
        let full = jacobian_pivots(polynomials.iter(), &variables, &mut work)?;
        if full.len() != rank {
            return Ok(false);
        }
        let claimed = self.polynomial_indices.iter().map(|&i| &polynomials[i]);
        Ok(jacobian_pivots(claimed, &self.variables, &mut work)?.len() == rank)
    }
}

/// Computes Jacobian rank symbolically over Q(x), with no specializations.
/// The polynomials are algebraically independent over Q exactly when this
/// rank equals `polynomials.len()` (the characteristic-zero Jacobian criterion).
pub fn symbolic_jacobian_rank(
    polynomials: &[Polynomial],
    limits: TcsLimits,
) -> Result<JacobianRankCertificate, TcsError> {
    let mut work = ExactWork::new(limits);
    let variables = variable_union(polynomials, &mut work)?;
    let pivots = jacobian_pivots(polynomials.iter(), &variables, &mut work)?;
    let (polynomial_indices, variables) = pivots
        .into_iter()
        .map(|(row, col)| (row, variables[col].clone()))
        .unzip();
    Ok(JacobianRankCertificate {
        polynomial_indices,
        variables,
    })
}

fn variable_union(
    polynomials: &[Polynomial],
    work: &mut ExactWork,
) -> Result<Vec<Symbol>, TcsError> {
    work.require_space(polynomials.len())?;
    let mut variables = BTreeSet::new();
    for polynomial in polynomials {
        work.charge(&[polynomial.variables().len().max(1)])?;
        for symbol in polynomial.variables() {
            if !variables.contains(symbol) {
                work.require_space(variables.len() + 1)?;
                variables.insert(symbol.clone());
            }
        }
    }
    Ok(variables.into_iter().collect())
}

fn jacobian_pivots<'a>(
    polynomials: impl ExactSizeIterator<Item = &'a Polynomial>,
    variables: &[Symbol],
    work: &mut ExactWork,
) -> Result<Vec<(usize, usize)>, TcsError> {
    let rows = polynomials.len();
    let columns = variables.len();
    if rows == 0 || columns == 0 {
        return Ok(Vec::new());
    }
    work.charge_matrix(rows, columns)?;
    let mut matrix = polynomials
        .map(|p| {
            work.require_space(p.term_count())?;
            work.charge(&[columns, p.term_count(), p.variables().len().max(1)])?;
            variables
                .iter()
                .map(|v| differentiate(p, v))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut row_ids = (0..rows).collect::<Vec<_>>();
    let mut pivots = Vec::new();
    for col in 0..columns {
        let row = pivots.len();
        if row == rows {
            break;
        }
        work.charge(&[rows - row])?;
        let Some(pivot_row) = (row..rows).find(|&r| !matrix[r][col].is_zero()) else {
            continue;
        };
        matrix.swap(row, pivot_row);
        row_ids.swap(row, pivot_row);
        pivots.push((row_ids[row], col));
        let (upper, lower) = matrix.split_at_mut(row + 1);
        eliminate_column(&upper[row], lower, col, work)?;
    }
    Ok(pivots)
}

fn differentiate(f: &Polynomial, variable: &Symbol) -> Result<Polynomial, TcsError> {
    let Ok(column) = f.variables().binary_search(variable) else {
        return Ok(Polynomial::zero());
    };
    let expressions = f
        .terms()
        .filter(|(powers, _)| powers[column] != 0)
        .map(|(powers, coefficient)| {
            let scalar = Expr::from_normalized_rational(coefficient * BigInt::from(powers[column]));
            let mut factors = vec![scalar];
            for (i, (&power, symbol)) in powers.iter().zip(f.variables()).enumerate() {
                let power = power - u32::from(i == column);
                if power != 0 {
                    factors.push(Expr::pow(Expr::symbol(symbol.name()), power).map_err(|_| {
                        TcsError::Unsupported("exact derivative monomial construction")
                    })?);
                }
            }
            Ok(Expr::mul(factors))
        })
        .collect::<Result<Vec<_>, TcsError>>()?;
    Polynomial::from_expr(&Expr::add(expressions)).map_err(polynomial_error)
}

fn eliminate_column(
    pivot: &[Polynomial],
    lower: &mut [Vec<Polynomial>],
    column: usize,
    work: &mut ExactWork,
) -> Result<(), TcsError> {
    work.charge(&[lower.len()])?;
    for row in lower {
        let below = std::mem::take(&mut row[column]);
        if below.is_zero() {
            continue;
        }
        // Over Q(x), multiplying by the nonzero pivot and subtracting a
        // multiple of the pivot row is invertible; no polynomial division is needed.
        for (entry, top) in row[column + 1..].iter_mut().zip(&pivot[column + 1..]) {
            work.charge(&[1])?;
            let left = bounded_mul(&pivot[column], entry, work)?;
            let right = bounded_mul(&below, top, work)?;
            let terms = left
                .term_count()
                .checked_add(right.term_count())
                .ok_or(TcsError::LimitExceeded("Jacobian polynomial support"))?;
            work.require_space(terms)?;
            work.charge(&[
                terms,
                left.variables().len().max(right.variables().len()).max(1),
            ])?;
            *entry = left - right;
        }
    }
    Ok(())
}

fn bounded_mul(
    left: &Polynomial,
    right: &Polynomial,
    work: &mut ExactWork,
) -> Result<Polynomial, TcsError> {
    if left.is_zero() || right.is_zero() {
        return Ok(Polynomial::zero());
    }
    let pairs = left
        .term_count()
        .checked_mul(right.term_count())
        .ok_or(TcsError::LimitExceeded("Jacobian polynomial products"))?;
    work.require_space(pairs)?;
    work.charge(&[
        pairs,
        left.variables().len().max(right.variables().len()).max(1),
    ])?;
    left.mul(right).map_err(polynomial_error)
}
