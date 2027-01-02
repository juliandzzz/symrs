//! Bounds and polynomial coordinates in a rational coefficient field.

use std::collections::HashMap;

use symrs_algebra::{RationalFunctionMatrix, RationalFunctionMatrixError};
use thiserror::Error;

use crate::math::rational_function::{RationalFunction as Rat, RationalFunctionError};
use crate::{Expr, Polynomial, Symbol};

/// Limits for exact q-hypergeometric search and arithmetic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QHypergeometricLimits {
    degree: usize,
    dispersion: usize,
    order: usize,
    entries: usize,
    coefficient_bits: usize,
}

impl Default for QHypergeometricLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl QHypergeometricLimits {
    #[must_use]
    pub const fn with_coefficient_bits(mut self, value: usize) -> Self {
        self.coefficient_bits = value;
        self
    }

    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            degree: usize::MAX,
            dispersion: usize::MAX,
            order: usize::MAX,
            entries: usize::MAX,
            coefficient_bits: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_degree(mut self, value: usize) -> Self {
        self.degree = value;
        self
    }

    #[must_use]
    pub const fn with_dispersion(mut self, value: usize) -> Self {
        self.dispersion = value;
        self
    }

    #[must_use]
    pub const fn with_order(mut self, value: usize) -> Self {
        self.order = value;
        self
    }

    #[must_use]
    pub const fn with_entries(mut self, value: usize) -> Self {
        self.entries = value;
        self
    }

    /// Bounds exponents, dispersion shifts, telescoper order, and matrix entries.
    #[must_use]
    pub const fn new(degree: usize, dispersion: usize, order: usize, entries: usize) -> Self {
        Self {
            degree,
            dispersion,
            order,
            entries,
            ..Self::unbounded()
        }
    }

    pub(super) fn check_degree(self, degree: usize) -> Result<(), QHypergeometricError> {
        check_limit("polynomial degree or index", degree, self.degree)
    }

    pub(super) fn check_dispersion(self, shift: usize) -> Result<(), QHypergeometricError> {
        check_limit("dispersion shifts", shift, self.dispersion)
    }

    pub(super) fn orders(self) -> std::ops::RangeInclusive<usize> {
        0..=self.order
    }

    pub(super) fn check_matrix(
        self,
        rows: usize,
        columns: usize,
    ) -> Result<(), QHypergeometricError> {
        check_limit(
            "matrix entries",
            rows.checked_mul(columns)
                .ok_or(QHypergeometricError::DimensionOverflow)?,
            self.entries,
        )
    }

    pub(super) fn check_size(self, value: &Rat) -> Result<(), QHypergeometricError> {
        for p in [value.numerator(), value.denominator()] {
            self.check_matrix(p.term_count(), 1)?;
            for (exponents, c) in p.terms() {
                self.check_degree(exponents.iter().map(|&x| x as usize).max().unwrap_or(0))?;
                check_limit(
                    "coefficient bits",
                    c.numer().bits().max(c.denom().bits()) as usize,
                    self.coefficient_bits,
                )?;
            }
        }
        Ok(())
    }
}

/// Failure or a certified negative result from the q-hypergeometric algorithms.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum QHypergeometricError {
    #[error("matrix dimensions overflow")]
    DimensionOverflow,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("q and index variables must be distinct and include every variable in the input")]
    InvalidVariables,
    #[error("a nonzero term must have nonzero shift quotients")]
    ZeroShiftQuotient,
    #[error("the two shift quotients do not commute")]
    IncompatibleShiftQuotients,
    #[error("no rational q-hypergeometric antidifference exists")]
    NoRationalAntidifference,
    #[error("no telescoper found through order {0}")]
    TelescoperOrderLimit(usize),
    #[error("{resource} needs {actual}, exceeding the limit {maximum}")]
    ResourceLimit {
        resource: &'static str,
        actual: usize,
        maximum: usize,
    },
    #[error("constructed certificate failed an exact identity")]
    InvalidCertificate,
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    LinearAlgebra(#[from] RationalFunctionMatrixError),
}

/// Multiplicative shift of the chosen index coordinate by q^amount.
pub(super) fn shift(
    value: &Rat,
    q: &Symbol,
    index: &Symbol,
    amount: i32,
) -> Result<Rat, QHypergeometricError> {
    let scale = Rat::variable(q.clone()).pow(amount.unsigned_abs())?;
    let index_value = Rat::variable(index.clone());
    let shifted = if amount >= 0 {
        index_value.mul(&scale)?
    } else {
        index_value.div(&scale)?
    };
    Ok(value.substitute(&HashMap::from([(index.clone(), shifted)]))?)
}

pub(super) fn validate_variables(
    value: &Rat,
    variables: &[&Symbol],
    limits: QHypergeometricLimits,
) -> Result<(), QHypergeometricError> {
    if variables
        .iter()
        .enumerate()
        .any(|(i, v)| variables[i + 1..].contains(v))
    {
        return Err(QHypergeometricError::InvalidVariables);
    }
    // Every other symbol spans the rational coefficient field Q(q, parameters),
    // so q-hypergeometric searches accept additional symbolic parameters.
    limits.check_size(value)
}

pub(super) fn degree(value: &Polynomial, index: &Symbol) -> usize {
    let Some(i) = value.variables().iter().position(|v| v == index) else {
        return 0;
    };
    value.terms().map(|(e, _)| e[i] as usize).max().unwrap_or(0)
}

/// Coefficients in the index coordinate, with the remaining variables in the field.
pub(super) fn coefficients(
    value: &Rat,
    index: &Symbol,
    limits: QHypergeometricLimits,
) -> Result<Vec<Rat>, QHypergeometricError> {
    limits.check_size(value)?;
    if value.denominator().variables().contains(index) {
        return Err(QHypergeometricError::InvalidCertificate);
    }
    let p = value.numerator();
    let variables = p.variables();
    let Some(position) = variables.iter().position(|v| v == index) else {
        return Ok(vec![value.clone()]);
    };
    let mut groups = vec![Vec::new(); degree(p, index) + 1];
    for (exps, c) in p.terms() {
        let factors = variables
            .iter()
            .zip(exps)
            .enumerate()
            .filter(|(i, (_, exponent))| *i != position && **exponent > 0)
            .map(|(_, (v, exponent))| {
                Expr::pow(Expr::symbol(v.name()), *exponent).expect("nonnegative power")
            });
        groups[exps[position] as usize].push(Expr::mul(
            std::iter::once(Expr::from_normalized_rational(c.clone())).chain(factors),
        ));
    }
    let denominator = Rat::from_polynomial(value.denominator().clone());
    groups
        .into_iter()
        .map(|g| Ok(Rat::from_expr_algebraic(&Expr::add(g))?.div(&denominator)?))
        .collect()
}

pub(super) fn from_coefficients(
    coefficients: &[Rat],
    index: &Symbol,
    limits: QHypergeometricLimits,
) -> Result<Rat, QHypergeometricError> {
    let variable = Rat::variable(index.clone());
    let mut value = Rat::zero();
    for c in coefficients.iter().rev() {
        value = value.mul(&variable)?.add(c)?;
        limits.check_size(&value)?;
    }
    Ok(value)
}

pub(super) fn kernel(
    mut columns: Vec<Vec<Rat>>,
    limits: QHypergeometricLimits,
) -> Result<RationalFunctionMatrix, QHypergeometricError> {
    let count = columns
        .iter()
        .map(Vec::len)
        .max()
        .expect("at least one coefficient column");
    limits.check_matrix(count, columns.len())?;
    for column in &mut columns {
        column.resize(count, Rat::zero());
    }
    Ok(RationalFunctionMatrix::from_rows(columns)?
        .transpose()?
        .nullspace_basis()?)
}

fn check_limit(
    resource: &'static str,
    actual: usize,
    maximum: usize,
) -> Result<(), QHypergeometricError> {
    if actual > maximum {
        return Err(QHypergeometricError::ResourceLimit {
            resource,
            actual,
            maximum,
        });
    }
    Ok(())
}
