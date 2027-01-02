use std::collections::BTreeMap;

use symrs::{DomainCondition, Expr, SymbolicExprMatrix};
use symrs_algebra::GaussianRational;
use symrs_algebra::linear::{MatrixField, exact_field::FieldError, normal_forms::DenseMatrix};

use super::{Cartesian, Entries, ExactSteadyState, LindbladError};

pub(super) fn solve_symbolic(
    coefficients: &Entries<Cartesian>,
    dimension: usize,
    conditions: &[DomainCondition],
) -> Result<SymbolicExprMatrix, LindbladError> {
    symrs_core::check_cancelled()?;
    let size = dimension * dimension;
    let height = size.checked_add(1).ok_or(LindbladError::Storage)?;
    let trace_row = (0..dimension).map(|i| (size, i * (dimension + 1), Expr::integer(1)));
    let entries = coefficients
        .iter()
        .flat_map(|(&(out, input), coefficient)| {
            hermitian_entries(out, input, dimension, coefficient)
        });
    let system = SymbolicExprMatrix::from_triplets(height, size, entries.chain(trace_row))?;
    let one = Expr::integer(1).with_conditions(conditions.iter().cloned());
    let rhs = SymbolicExprMatrix::from_triplets(height, 1, [(size, 0, one)])?;
    let vector = system.solve(&rhs)?;
    unpack_hermitian(&vector, dimension)
}

// The upper triangle stores real parts, the lower triangle the imaginary
// parts of the transposed entries, and the diagonal contains real values.
fn hermitian_entries(
    out: usize,
    input: usize,
    d: usize,
    coefficient: &Cartesian,
) -> impl Iterator<Item = (usize, usize, Expr)> {
    let (r, c) = (out / d, out % d);
    let (a, b) = (input / d, input % d);
    let x = a.min(b) * d + a.max(b);
    let y = a.max(b) * d + a.min(b);
    let (real, imag) = coefficient.parts();
    let dual = c * d + r;
    // (u + iv)(x ± iy) = (ux ∓ vy) + i(vx ± uy). The lower output is redundant.
    [
        (r <= c).then(|| (out, x, real.clone())),
        (r <= c && a != b).then(|| (out, y, if a < b { negate(imag) } else { imag.clone() })),
        (r < c).then(|| (dual, x, imag.clone())),
        (r < c && a != b).then(|| (dual, y, if a < b { real.clone() } else { negate(real) })),
    ]
    .into_iter()
    .flatten()
}

fn unpack_hermitian(
    vector: &SymbolicExprMatrix,
    dimension: usize,
) -> Result<SymbolicExprMatrix, LindbladError> {
    let mut entries = Vec::new();
    let count = vector.rows().checked_add(1).ok_or(LindbladError::Storage)?;
    super::check_storage::<(usize, usize, Expr)>(count, 1)?;
    entries.try_reserve_exact(count)?;
    for row in 0..dimension {
        symrs_core::check_cancelled()?;
        let index = row * (dimension + 1);
        entries.push((row, row, vector.entry(index, 0)?));
        for column in row + 1..dimension {
            let real = vector.entry(row * dimension + column, 0)?;
            let imag = vector.entry(column * dimension + row, 0)?;
            let value = Cartesian::new(real, imag);
            entries.push((row, column, value.to_expr()));
            entries.push((column, row, super::Scalar::conjugate(&value).to_expr()));
        }
    }
    let guard = Expr::integer(0).with_conditions(vector.domain_conditions().iter().cloned());
    entries.push((0, 0, guard));
    Ok(SymbolicExprMatrix::from_triplets(
        dimension, dimension, entries,
    )?)
}

fn negate(value: &Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value.clone()])
}

pub(super) fn solve_exact(
    coefficients: &Entries<GaussianRational>,
    dimension: usize,
) -> Result<ExactSteadyState, LindbladError> {
    let size = dimension * dimension;
    symrs_core::check_cancelled().map_err(FieldError::Cancelled)?;

    // Omit modes absent from both sides of L and from the trace. Their rows are
    // zero and their columns remain free, so nullity still uses the full d².
    let mut active = BTreeMap::new();
    for &(out, input) in coefficients.keys() {
        symrs_core::check_cancelled().map_err(FieldError::Cancelled)?;
        active.insert(out, 0);
        active.insert(input, 0);
    }
    for i in 0..dimension {
        active.insert(i * (dimension + 1), 0);
    }
    for (column, index) in active.values_mut().enumerate() {
        *index = column;
    }
    let rhs = active.len();
    let width = rhs.checked_add(1).ok_or(LindbladError::Storage)?;
    let cells = super::check_storage::<GaussianRational>(width, width)?;
    let mut entries = Vec::new();
    entries.try_reserve_exact(cells)?;
    let zero = GaussianRational::zero();
    for row in 0..width {
        symrs_core::check_cancelled().map_err(FieldError::Cancelled)?;
        entries.resize((row + 1) * width, zero.clone());
    }
    for (&(out, input), coefficient) in coefficients {
        symrs_core::check_cancelled().map_err(FieldError::Cancelled)?;
        entries[active[&out] * width + active[&input]] = coefficient.clone();
    }
    // Append Tr(X) = 1 to the row-major stationary equations.
    for i in 0..dimension {
        let diagonal = active[&(i * (dimension + 1))];
        entries[rhs * width + diagonal] = GaussianRational::one();
    }
    entries[cells - 1] = GaussianRational::one();
    let system = DenseMatrix::new(width, width, entries).map_err(FieldError::Shape)?;
    let reduced = GaussianRational::zero().rref_augmented(system, rhs)?;
    let rank = reduced.pivots.len();
    if (rank..width).any(|row| !reduced.matrix[(row, rhs)].is_zero()) {
        return Ok(ExactSteadyState::Inconsistent);
    }
    if rank != size {
        return Ok(ExactSteadyState::NonUnique {
            free_parameters: size - rank,
        });
    }
    // Full rank implies that all coordinates are active in row-major order.
    let mut solution = Vec::new();
    solution.try_reserve_exact(dimension)?;
    for row in 0..dimension {
        symrs_core::check_cancelled().map_err(FieldError::Cancelled)?;
        let mut values = Vec::new();
        values.try_reserve_exact(dimension)?;
        for col in 0..dimension {
            values.push(reduced.matrix[(row * dimension + col, rhs)].clone());
        }
        solution.push(values);
    }
    Ok(ExactSteadyState::Unique(solution))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_elimination_is_not_a_stationary_state() {
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || solve_exact(&Entries::new(), 1));
        assert!(matches!(
            result,
            Err(LindbladError::Elimination(FieldError::Cancelled(_)))
        ));
    }

    #[test]
    fn inconsistent_trace_equation_is_not_reported_as_rank_deficient() {
        // Synthetic non-GKSL matrix imposing X=0 alongside Tr(X)=1.
        assert_eq!(
            solve_exact(&Entries::from([((0, 0), GaussianRational::one())]), 1).unwrap(),
            ExactSteadyState::Inconsistent
        );
    }
}
