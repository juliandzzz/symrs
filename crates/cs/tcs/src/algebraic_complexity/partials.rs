//! The Nisan–Wigderson matrix and its monomial-shifted extension.

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_traits::One;
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionMatrix};
use symrs_core::Symbol;

use super::{ExactWork, matrix_error};
use crate::{TcsError, TcsLimits};

/// Coefficient matrix whose rows are ordinary derivatives multiplied by monomials.
#[derive(Clone, Debug)]
pub struct PartialDerivativeMatrix {
    variables: Vec<Symbol>,
    derivatives: Vec<Box<[u32]>>,
    shifts: Vec<Box<[u32]>>,
    monomials: Vec<Box<[u32]>>,
    coefficients: RationalFunctionMatrix,
}

impl PartialDerivativeMatrix {
    /// Variable order shared by all exponent vectors.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Derivative multi-indices, in lexicographic order (outer row index).
    pub fn derivatives(&self) -> &[Box<[u32]>] {
        &self.derivatives
    }

    /// Shift monomials, in lexicographic order (inner row index).
    pub fn shifts(&self) -> &[Box<[u32]>] {
        &self.shifts
    }

    /// Column monomials, in lexicographic order.
    pub fn monomials(&self) -> &[Box<[u32]>] {
        &self.monomials
    }

    /// The exact coefficient matrix, whose entries are all constants in Q.
    pub fn coefficients(&self) -> &RationalFunctionMatrix {
        &self.coefficients
    }

    /// Dimension over Q of the span of the shifted partials.
    pub fn rank(&self, limits: TcsLimits) -> Result<usize, TcsError> {
        let (rows, cols) = self.coefficients.shape();
        ExactWork::new(limits).charge_elimination(rows, cols)?;
        self.coefficients.rank().map_err(matrix_error)
    }
}

/// Nisan–Wigderson matrix of all order-`order` ordinary partial derivatives.
pub fn partial_derivative_matrix(
    polynomial: &Polynomial,
    order: u32,
    limits: TcsLimits,
) -> Result<PartialDerivativeMatrix, TcsError> {
    shifted_partial_derivative_matrix(polynomial, order, 0, limits)
}

/// Rows are `x^beta * (partial^alpha f)`, with `|alpha| = order` and
/// `|beta| <= shift_degree`. Columns contain all monomials with degree in
/// `d - order ..= d - order + shift_degree` for each nonzero homogeneous
/// component of `f` of degree `d >= order` (only degree zero if there are no
/// variables). Zero columns in those blocks are retained. The zero polynomial
/// and inputs differentiated entirely away have no columns.
pub fn shifted_partial_derivative_matrix(
    f: &Polynomial,
    order: u32,
    shift_degree: u32,
    limits: TcsLimits,
) -> Result<PartialDerivativeMatrix, TcsError> {
    let mut work = ExactWork::new(limits);
    let n = f.variables().len();
    work.require_space(n)?;
    work.charge(&[f.term_count(), n.max(1)])?;
    let derivative_count = monomial_count(n, order, &mut work)?;
    // The last coordinate accounts for unused shift degree.
    let shift_slots = n
        .checked_add(1)
        .ok_or(TcsError::LimitExceeded("shift variables"))?;
    let shift_count = monomial_count(shift_slots, shift_degree, &mut work)?;
    let rows = derivative_count
        .checked_mul(shift_count)
        .ok_or(TcsError::LimitExceeded("shifted partial derivative rows"))?;
    work.require_space(rows)?;

    let degrees = if rows == 0 {
        BTreeSet::new()
    } else {
        column_degrees(f, order, if n == 0 { 0 } else { shift_degree }, &mut work)?
    };
    let mut columns = 0usize;
    for &degree in &degrees {
        columns = columns
            .checked_add(monomial_count(n, degree, &mut work)?)
            .ok_or(TcsError::LimitExceeded("partial derivative columns"))?;
        work.require_space(columns)?;
    }
    work.charge_matrix(rows, columns)?;
    let lookup = (usize::BITS - columns.leading_zeros()) as usize;
    work.charge(&[columns, n.max(1), lookup])?;
    if columns != 0 {
        work.charge(&[derivative_count, f.term_count(), n.max(1)])?;
        work.charge(&[derivative_count, f.term_count(), order as usize])?;
        work.charge(&[rows, f.term_count(), n.max(1), lookup])?;
    }

    let mut monomials = Vec::with_capacity(columns);
    for degree in degrees {
        monomials.extend(exponent_vectors(n, degree));
    }
    monomials.sort_unstable();
    let derivatives = exponent_vectors(n, order).collect::<Vec<_>>();
    let shifts = exponent_vectors(shift_slots, shift_degree)
        .map(|powers| powers[..n].into())
        .collect::<Vec<_>>();
    let mut entries = vec![RationalFunction::zero(); rows * columns];
    if columns != 0 {
        write_coefficients(f, &derivatives, &shifts, &monomials, &mut entries)?;
    }
    let coefficients = RationalFunctionMatrix::new(rows, columns, entries).map_err(matrix_error)?;
    Ok(PartialDerivativeMatrix {
        variables: f.variables().to_vec(),
        derivatives,
        shifts,
        monomials,
        coefficients,
    })
}

fn write_coefficients(
    f: &Polynomial,
    derivatives: &[Box<[u32]>],
    shifts: &[Box<[u32]>],
    monomials: &[Box<[u32]>],
    entries: &mut [RationalFunction],
) -> Result<(), TcsError> {
    for (derivative_idx, derivative) in derivatives.iter().enumerate() {
        for (powers, coefficient) in f.terms() {
            if powers
                .iter()
                .zip(derivative)
                .any(|(power, count)| power < count)
            {
                continue;
            }
            let factor = powers
                .iter()
                .zip(derivative)
                .flat_map(|(&power, &count)| (power - count)..power)
                .fold(BigInt::one(), |factor, k| factor * (k + 1));
            let value = RationalFunction::from_rational(coefficient * factor);
            for (shift_idx, shift) in shifts.iter().enumerate() {
                let exponents = powers
                    .iter()
                    .zip(derivative)
                    .zip(shift)
                    .map(|((&power, &count), &offset)| {
                        (power - count)
                            .checked_add(offset)
                            .ok_or(TcsError::LimitExceeded("shifted monomial exponent"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let column = monomials
                    .binary_search_by(|m| m.as_ref().cmp(&exponents))
                    .map_err(|_| {
                        TcsError::Unsupported("shifted monomial absent from its degree block")
                    })?;
                let row = derivative_idx * shifts.len() + shift_idx;
                entries[row * monomials.len() + column] = value.clone();
            }
        }
    }
    Ok(())
}

fn column_degrees(
    f: &Polynomial,
    order: u32,
    shift_degree: u32,
    work: &mut ExactWork,
) -> Result<BTreeSet<u32>, TcsError> {
    let mut degrees = BTreeSet::new();
    for (powers, _) in f.terms() {
        let degree = powers
            .iter()
            .try_fold(0u32, |sum, &power| sum.checked_add(power))
            .ok_or(TcsError::LimitExceeded("polynomial total degree"))?;
        if let Some(after_derivative) = degree.checked_sub(order) {
            let end = after_derivative
                .checked_add(shift_degree)
                .ok_or(TcsError::LimitExceeded("shifted total degree"))?;
            let shifts = (shift_degree as usize)
                .checked_add(1)
                .ok_or(TcsError::LimitExceeded("shift degrees"))?;
            work.charge(&[shifts])?;
            for degree in after_derivative..=end {
                if !degrees.contains(&degree) {
                    work.require_space(degrees.len() + 1)?;
                    degrees.insert(degree);
                }
            }
        }
    }
    Ok(degrees)
}

fn monomial_count(n: usize, degree: u32, work: &mut ExactWork) -> Result<usize, TcsError> {
    if n == 0 {
        let count = usize::from(degree == 0);
        work.require_space(count)?;
        work.charge(&[count])?;
        return Ok(count);
    }
    let separators = n - 1;
    let degree = degree as usize;
    let top = separators
        .checked_add(degree)
        .ok_or(TcsError::LimitExceeded("monomial count"))?;
    let mut count = 1usize;
    for part in 1..=separators.min(degree) {
        work.charge(&[1])?;
        let next = count as u128 * (top - part + 1) as u128 / part as u128;
        count = usize::try_from(next).map_err(|_| TcsError::LimitExceeded("monomial count"))?;
        work.require_space(count)?;
    }
    work.require_space(count)?;
    work.charge(&[count, n])?;
    Ok(count)
}

fn exponent_vectors(n: usize, degree: u32) -> impl Iterator<Item = Box<[u32]>> {
    let mut next = if n == 0 && degree != 0 {
        None
    } else {
        let mut powers = vec![0; n].into_boxed_slice();
        if let Some(last) = powers.last_mut() {
            *last = degree;
        }
        Some(powers)
    };
    std::iter::from_fn(move || {
        let powers = next.take()?;
        if let Some(i) = powers
            .iter()
            .rposition(|&power| power != 0)
            .filter(|&i| i > 0)
        {
            let mut successor = powers.clone();
            successor[i - 1] += 1;
            successor[i] = 0;
            successor[n - 1] = powers[i] - 1;
            next = Some(successor);
        }
        Some(powers)
    })
}
