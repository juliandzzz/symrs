//! Symbolic Jacobian rank in characteristic zero.

use std::collections::BTreeSet;

use symrs_algebra::linear::exact_field::FieldError;
use symrs_algebra::linear::fraction_free::{
    CanonicalRing, ExactDivRing, RankProfile, RingContext, rank_profile_metered,
};
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_algebra::{Polynomial, RationalFunctionError};
use symrs_core::{Cancelled, Symbol};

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
        if full.rank() != rank {
            return Ok(false);
        }
        let claimed = self.polynomial_indices.iter().map(|&i| &polynomials[i]);
        Ok(jacobian_pivots(claimed, &self.variables, &mut work)?.rank() == rank)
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
    Ok(JacobianRankCertificate {
        polynomial_indices: pivots.pivot_rows,
        variables: pivots
            .pivot_columns
            .into_iter()
            .map(|column| variables[column].clone())
            .collect(),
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
) -> Result<RankProfile, TcsError> {
    let rows = polynomials.len();
    let columns = variables.len();
    work.charge_matrix(rows, columns)?;
    let mut entries = Vec::new();
    for p in polynomials {
        work.require_space(p.term_count())?;
        work.charge(&[columns, p.term_count(), p.variables().len().max(1)])?;
        for variable in variables {
            symrs_core::check_cancelled()?;
            entries.push(p.partial_derivative(variable));
        }
    }
    let matrix = DenseMatrix::new(rows, columns, entries)
        .map_err(|_| TcsError::LimitExceeded("Jacobian dimensions"))?;
    let mut failure = None;
    rank_profile_metered(work, &matrix, &mut |steps| {
        work.charge(&[steps]).map_err(|error| {
            failure = Some(error);
            Cancelled::requested()
        })
    })
    .map_err(|error| match error {
        FieldError::Cancelled(e) => failure.unwrap_or_else(|| e.into()),
        FieldError::Arithmetic(e) => e,
        FieldError::Shape(_) => TcsError::LimitExceeded("Jacobian dimensions"),
        FieldError::NonUnit => TcsError::Unsupported("inexact Jacobian minor division"),
    })
}

// A Bareiss update counts as one matrix operation, but each polynomial
// operation also consumes support and work proportional to its terms.
impl RingContext<Polynomial> for ExactWork {
    type Error = TcsError;
    fn zero(&self) -> Polynomial {
        Polynomial::zero()
    }
    fn one(&self) -> Polynomial {
        Polynomial::one()
    }
    fn try_is_zero(&self, x: &Polynomial) -> Result<bool, TcsError> {
        Ok(x.is_zero())
    }
    fn add(&self, x: &Polynomial, y: &Polynomial) -> Result<Polynomial, TcsError> {
        self.charge_terms(x, y, x.term_count().checked_add(y.term_count()))?;
        Ok(x + y)
    }
    fn sub(&self, x: &Polynomial, y: &Polynomial) -> Result<Polynomial, TcsError> {
        self.charge_terms(x, y, x.term_count().checked_add(y.term_count()))?;
        Ok(x - y)
    }
    fn mul(&self, x: &Polynomial, y: &Polynomial) -> Result<Polynomial, TcsError> {
        self.charge_terms(x, y, x.term_count().checked_mul(y.term_count()))?;
        x.mul(y).map_err(polynomial_error)
    }
}

impl ExactDivRing<Polynomial> for ExactWork {
    fn div_exact(&self, x: &Polynomial, y: &Polynomial) -> Result<Option<Polynomial>, TcsError> {
        self.charge(&[x.term_count(), y.term_count()])?;
        let quotient = CanonicalRing.div_exact(x, y).map_err(|error| match error {
            RationalFunctionError::Polynomial(error) => polynomial_error(error),
            RationalFunctionError::ExponentOverflow => {
                TcsError::LimitExceeded("polynomial exponent range")
            }
            _ => TcsError::Unsupported("exact Jacobian minor division"),
        })?;
        if let Some(q) = &quotient {
            self.require_space(q.term_count())?;
        }
        Ok(quotient)
    }
}

impl ExactWork {
    fn charge_terms(
        &self,
        x: &Polynomial,
        y: &Polynomial,
        terms: Option<usize>,
    ) -> Result<(), TcsError> {
        let terms = terms.ok_or(TcsError::LimitExceeded("Jacobian polynomial support"))?;
        self.require_space(terms)?;
        self.charge(&[terms, x.variables().len().max(y.variables().len()).max(1)])
    }
}
