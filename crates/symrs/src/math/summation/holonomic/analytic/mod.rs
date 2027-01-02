//! Certified continuation of polynomial differential equations along exact paths.
//! Ordinary jets use **derivatives**, not divided derivatives. Regular-singular
//! germs use powers times divided logarithms, on the principal determination
//! of the first segment. Subsequent branches are fixed by the path.
//!
//! Precision is a binary working/output grid, not a promise of relative accuracy:
//! input uncertainty and ill-conditioned continuation are included in the output.

mod recurrence;
mod series;

#[cfg(test)]
mod tests;

use num_complex::Complex;
use num_rational::BigRational;
use symrs_algebra::ball::{ComplexBall, Error, Result, linear};
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_core::check_cancelled;

use super::super::ore::DifferentialOreOperator;
use recurrence::{Recurrence, check_segment, order};

/// Exact Gaussian rational path vertex.
pub type Point = Complex<BigRational>;
type Matrix = Vec<Vec<ComplexBall>>;
const SIZE: Error = Error::Limit("analytic continuation storage or index overflow");

/// Continue initial `[y, y', ..., y^(r-1)]` along ordinary segments.
/// Rejects empty paths, singular endpoints and crossings, including irrational roots.
pub fn continue_solution(
    op: &DifferentialOreOperator,
    path: &[Point],
    initial: &[ComplexBall],
    precision: BinaryPrecision,
) -> Result<Vec<ComplexBall>> {
    if initial.len() != order(op)? {
        return Err(Error::DimensionMismatch);
    }
    let work = guarded(precision);
    let matrix = transport(op, path, column(initial, work), work)?;
    Ok(project(matrix, precision))
}

/// Certified matrix in derivative coordinates; columns are solutions of the
/// successive unit initial jets. Closed paths give monodromy matrices.
pub fn transition_matrix(
    op: &DifferentialOreOperator,
    path: &[Point],
    precision: BinaryPrecision,
) -> Result<Vec<Vec<ComplexBall>>> {
    let work = guarded(precision);
    let mut result = transport(op, path, identity(order(op)?, work), work)?;
    for value in result.iter_mut().flatten() {
        *value = value.rounded(precision);
    }
    Ok(result)
}

/// Start at a regular singular point with rational indicial exponent `alpha`.
/// Supply the free coefficients of `(x-c)^(alpha+n) log(x-c)^j/j!` in increasing
/// nonnegative integer n, then 0 <= j < multiplicity(alpha+n). For example
/// `[1,0]` selects J₀ at its double indicial root zero. Different residue classes
/// of exponents can be continued separately and added by linearity.
pub fn continue_frobenius(
    op: &DifferentialOreOperator,
    path: &[Point],
    alpha: &BigRational,
    coefficients: &[ComplexBall],
    precision: BinaryPrecision,
) -> Result<Vec<ComplexBall>> {
    let work = guarded(precision);
    let matrix = frobenius(op, path, alpha, Some(coefficients), work)?;
    Ok(project(matrix, precision))
}

/// Match an ordinary initial jet to a full rational Frobenius basis at the
/// final singular vertex. Supply one lowest exponent per integer residue class.
/// The returned blocks (in this order) have the convention of [`continue_frobenius`].
/// A non-certified inverse is an error, never a point estimate.
pub fn match_frobenius(
    op: &DifferentialOreOperator,
    path: &[Point],
    exponents: &[BigRational],
    initial: &[ComplexBall],
    precision: BinaryPrecision,
) -> Result<Vec<ComplexBall>> {
    let r = order(op)?;
    if initial.len() != r || exponents.is_empty() || exponents.len() > r {
        return Err(Error::DimensionMismatch);
    }
    let work = guarded(precision);
    let reversed: Vec<_> = path.iter().rev().cloned().collect();
    let mut basis = vec![Vec::new(); r];
    for (i, alpha) in exponents.iter().enumerate() {
        if exponents[..i].iter().any(|b| (alpha - b).is_integer()) {
            return Err(Error::Domain("duplicate Frobenius class"));
        }
        let block = frobenius(op, &reversed, alpha, None, work)?;
        for (row, columns) in basis.iter_mut().zip(block) {
            row.extend(columns);
        }
    }
    if basis[0].len() != r {
        return Err(Error::DimensionMismatch);
    }
    let mut system = Vec::with_capacity(2 * r);
    for row in &basis {
        system.push(
            row.iter()
                .flat_map(|x| [x.real().clone(), x.imaginary().neg()])
                .collect(),
        );
        system.push(
            row.iter()
                .flat_map(|x| [x.imaginary().clone(), x.real().clone()])
                .collect(),
        );
    }
    let rhs: Vec<_> = initial
        .iter()
        .flat_map(|x| [x.real().rounded(work), x.imaginary().rounded(work)])
        .collect();
    let solution = linear::solve(&system, &rhs, work)?.ok_or(Error::NoCertificate)?;
    Ok(solution
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| ComplexBall::new(pair[0].rounded(precision), pair[1].rounded(precision)))
        .collect())
}

fn frobenius(
    op: &DifferentialOreOperator,
    path: &[Point],
    alpha: &BigRational,
    coefficients: Option<&[ComplexBall]>,
    work: BinaryPrecision,
) -> Result<Matrix> {
    let [center, target, ..] = path else {
        return Err(Error::Domain("missing Frobenius direction"));
    };
    if center == target {
        return Err(Error::Domain("zero Frobenius direction"));
    }
    check_segment(op, center, target, true)?;
    let rec = Recurrence::new(op, center, target, Some(alpha))?;
    let seeds = match coefficients {
        Some(values) => column(values, work),
        None => identity(rec.seeds, work),
    };
    let jet = series::evaluate(&rec, Some(alpha), &seeds, work)?;
    let mut remaining = path.to_vec();
    remaining[0] += rec.step;
    transport(op, &remaining, jet, work)
}

fn transport(
    op: &DifferentialOreOperator,
    path: &[Point],
    mut state: Matrix,
    work: BinaryPrecision,
) -> Result<Matrix> {
    let mut center = path.first().ok_or(Error::Domain("empty path"))?.clone();
    if path.len() == 1 {
        check_segment(op, &center, &center, false)?;
    }
    for target in &path[1..] {
        check_segment(op, &center, target, false)?;
        while center != *target {
            check_cancelled()?;
            let rec = Recurrence::new(op, &center, target, None)?;
            state = series::evaluate(&rec, None, &state, work)?;
            center += rec.step;
        }
    }
    Ok(state)
}

fn guarded(p: BinaryPrecision) -> BinaryPrecision {
    BinaryPrecision::new(p.bits() + 64).unwrap_or(p)
}

fn column(values: &[ComplexBall], precision: BinaryPrecision) -> Matrix {
    values.iter().map(|x| vec![x.rounded(precision)]).collect()
}

fn identity(n: usize, precision: BinaryPrecision) -> Matrix {
    let mut rows = vec![vec![ComplexBall::zero(precision); n]; n];
    for (i, row) in rows.iter_mut().enumerate() {
        row[i] = ComplexBall::one(precision);
    }
    rows
}

fn project(matrix: Matrix, precision: BinaryPrecision) -> Vec<ComplexBall> {
    matrix
        .into_iter()
        .flatten()
        .map(|x| x.rounded(precision))
        .collect()
}
