//! Exact realization of real matrix powers and the Sylvester linear system.

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use symrs::math::{
    PredicateDecision, SymbolicMatrixLimits, SymbolicMatrixResource, is_exact_positive,
};
use symrs::{Expr, SymbolicExprMatrix};

use super::super::{MatrixAttributes, MatrixCalcError};
use super::{
    cell_count, check_count, check_shape, determinant, inherit_conditions, inverse, scale,
};

pub(super) fn matrix_power(
    matrix: &SymbolicExprMatrix,
    exponent: &Expr,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let p = exponent
        .as_rational()
        .ok_or(MatrixCalcError::UnsupportedMatrixPower)?;
    if p.is_integer() {
        return power_integer(
            matrix,
            p.numer()
                .to_i64()
                .ok_or(MatrixCalcError::UnsupportedMatrixPower)?,
            limits,
        );
    }
    if diagonal(matrix) {
        return power_diagonal(matrix, p, limits);
    }
    if matrix.shape() != (2, 2) || p.denom() != &2.into() {
        return Err(MatrixCalcError::UnsupportedMatrixPower);
    }
    if !symmetric(matrix) || !positive(matrix, p.is_negative(), limits)? {
        return Err(MatrixCalcError::SpectralDomain);
    }
    let root = root_two(matrix, limits)?;
    power_integer(
        &root,
        p.numer()
            .to_i64()
            .ok_or(MatrixCalcError::UnsupportedMatrixPower)?,
        limits,
    )
}

pub(super) fn sylvester(
    a: &SymbolicExprMatrix,
    rhs: &SymbolicExprMatrix,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let n = a.shape().0;
    let value = if diagonal(a) {
        let mut spectrum = (0..n).map(|i| entry(a, i, i)).collect::<Vec<_>>();
        spectrum.sort_unstable();
        spectrum.dedup();
        check_count(
            cell_count((spectrum.len(), spectrum.len()))?,
            limits.max_input_entries,
            SymbolicMatrixResource::InputEntries,
        )?;
        let mut guards = Vec::new();
        for (i, x) in spectrum.iter().enumerate() {
            for y in &spectrum[i..] {
                let divisor = Expr::add([x.clone(), y.clone()]);
                if divisor.is_zero() {
                    return Err(MatrixCalcError::SingularSylvester);
                }
                if divisor.as_rational().is_none() {
                    guards.push(symrs::DomainCondition::NonZero(divisor));
                }
            }
        }
        let mut entries = Vec::new();
        for (i, j, value) in rhs.iter_stored() {
            let divisor = Expr::add([entry(a, i, i), entry(a, j, j)]);
            entries.push((i, j, Expr::mul([value.clone(), Expr::pow(divisor, -1)?])));
        }
        let result = SymbolicExprMatrix::from_triplets_with_limits(n, n, entries, limits)?;
        inherit_conditions(result, &guards, limits)?
    } else {
        let size = cell_count((n, n))?;
        check_shape((size, size), limits)?;
        check_count(
            a.stored_entries().saturating_mul(n).saturating_mul(2),
            limits.max_input_entries,
            SymbolicMatrixResource::InputEntries,
        )?;
        let rows = a.iter_stored().flat_map(|(i, j, coefficient)| {
            (0..n).flat_map(move |k| {
                [
                    (i * n + k, j * n + k, coefficient.clone()),
                    (k * n + j, k * n + i, coefficient.clone()),
                ]
            })
        });
        let system = SymbolicExprMatrix::from_triplets_with_limits(size, size, rows, limits)?;
        let column = SymbolicExprMatrix::from_triplets_with_limits(
            size,
            1,
            rhs.iter_stored().map(|(i, j, x)| (i * n + j, 0, x.clone())),
            limits,
        )?;
        let solved = system.solve_with_limits(&column, limits)?;
        let value = SymbolicExprMatrix::from_triplets_with_limits(
            n,
            n,
            solved
                .iter_stored()
                .map(|(i, _, x)| (i / n, i % n, x.clone())),
            limits,
        )?;
        inherit_conditions(value, solved.domain_conditions(), limits)?
    };
    inherit_conditions(
        value,
        a.domain_conditions().iter().chain(rhs.domain_conditions()),
        limits,
    )
}

pub(super) fn validate_attributes(
    matrix: &SymbolicExprMatrix,
    attrs: MatrixAttributes,
    limits: SymbolicMatrixLimits,
) -> Result<(), MatrixCalcError> {
    let n = matrix.shape().1;
    let ok = (!attrs.is_symmetric() || symmetric(matrix))
        && (!attrs.is_projector() || equal(&matrix.mul_with_limits(matrix, limits)?, matrix))
        && (!attrs.is_orthonormal()
            || equal(
                &matrix
                    .transpose_with_limits(limits)?
                    .mul_with_limits(matrix, limits)?,
                &SymbolicExprMatrix::identity_with_limits(n, limits)?,
            ))
        && (!(attrs.is_spd() || attrs.is_psd() && !attrs.is_projector())
            || positive(matrix, attrs.is_spd(), limits)?);
    if ok {
        Ok(())
    } else {
        Err(MatrixCalcError::ViolatedAttributes)
    }
}

fn power_integer(
    matrix: &SymbolicExprMatrix,
    exponent: i64,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let mut result = SymbolicExprMatrix::identity_with_limits(matrix.shape().0, limits)?;
    let mut n = exponent.unsigned_abs();
    let mut base = if exponent < 0 {
        inverse(matrix, limits)?
    } else {
        matrix.clone()
    };
    while n > 0 {
        if n & 1 == 1 {
            result = result.mul_with_limits(&base, limits)?;
        }
        n >>= 1;
        if n > 0 {
            base = base.mul_with_limits(&base, limits)?;
        }
    }
    inherit_conditions(result, matrix.domain_conditions(), limits)
}

fn power_diagonal(
    matrix: &SymbolicExprMatrix,
    p: &BigRational,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let n = matrix.shape().0;
    let mut entries = Vec::new();
    for i in 0..n {
        let value = entry(matrix, i, i);
        if !(is_exact_positive(&value) == PredicateDecision::True
            || value.is_zero() && !p.is_negative())
        {
            return Err(MatrixCalcError::SpectralDomain);
        }
        entries.push((i, i, Expr::pow_rational(value, p.clone())?));
    }
    let value = SymbolicExprMatrix::from_triplets_with_limits(n, n, entries, limits)?;
    inherit_conditions(value, matrix.domain_conditions(), limits)
}

fn root_two(
    matrix: &SymbolicExprMatrix,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, MatrixCalcError> {
    let half = BigRational::new(1.into(), 2.into());
    let delta = Expr::pow_rational(determinant(matrix, limits)?, half.clone())?;
    let numerator = matrix.add_with_limits(
        &scale(
            &SymbolicExprMatrix::identity_with_limits(2, limits)?,
            &delta,
            limits,
        )?,
        limits,
    )?;
    let denominator_squared = Expr::add([
        matrix.trace_with_limits(limits)?,
        Expr::mul([Expr::integer(2), delta]),
    ]);
    scale(
        &numerator,
        &Expr::pow_rational(denominator_squared, -half)?,
        limits,
    )
}

fn positive(
    matrix: &SymbolicExprMatrix,
    strict: bool,
    limits: SymbolicMatrixLimits,
) -> Result<bool, MatrixCalcError> {
    let n = matrix.shape().0;
    if diagonal(matrix) {
        return Ok((0..n).all(|i| {
            let x = entry(matrix, i, i);
            is_exact_positive(&x) == PredicateDecision::True || !strict && x.is_zero()
        }));
    }
    check_count(
        cell_count((n, n))?,
        limits.max_input_entries,
        SymbolicMatrixResource::InputEntries,
    )?;
    let mut rows = (0..n)
        .map(|i| (0..n).map(|j| entry(matrix, i, j)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    for k in 0..n {
        if rows[k][k].is_zero() && !strict {
            if rows[k][k..].iter().any(|e| !e.is_zero()) {
                return Ok(false);
            }
            continue;
        }
        if is_exact_positive(&rows[k][k]) != PredicateDecision::True {
            return Ok(false);
        }
        let factor = Expr::mul([Expr::integer(-1), Expr::pow(rows[k][k].clone(), -1)?]);
        for i in k + 1..n {
            for j in i..n {
                let value = Expr::add([
                    rows[i][j].clone(),
                    Expr::mul([rows[k][i].clone(), rows[k][j].clone(), factor.clone()]),
                ]);
                rows[i][j] = value.clone();
                rows[j][i] = value;
            }
        }
    }
    Ok(true)
}

fn diagonal(matrix: &SymbolicExprMatrix) -> bool {
    matrix.iter_stored().all(|(i, j, _)| i == j)
}

fn symmetric(matrix: &SymbolicExprMatrix) -> bool {
    matrix
        .iter_stored()
        .all(|(i, j, value)| matrix.get(j, i) == Some(value))
}

fn equal(a: &SymbolicExprMatrix, b: &SymbolicExprMatrix) -> bool {
    a.stored_entries() == b.stored_entries() && a.iter_stored().eq(b.iter_stored())
}

fn entry(matrix: &SymbolicExprMatrix, i: usize, j: usize) -> Expr {
    matrix
        .get(i, j)
        .cloned()
        .unwrap_or_else(|| Expr::integer(0))
}
