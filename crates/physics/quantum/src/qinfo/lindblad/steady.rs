use std::cmp::Ordering;

use symrs::{DomainCondition, Expr, SymbolicExprMatrix, SymbolicMatrixError};
use symrs_algebra::GaussianRational;

use super::{Cartesian, ExactSteadyState};

pub(super) fn solve_symbolic(
    coefficients: &[Vec<Cartesian>],
    dimension: usize,
    conditions: &[DomainCondition],
) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    let size = coefficients.len();
    let trace_row = (0..dimension).map(|i| (size, i * (dimension + 1), Expr::integer(1)));
    let entries = (0..size).flat_map(|out| {
        let (row, column) = (out / dimension, out % dimension);
        let project_imaginary = row > column;
        let output = if project_imaginary {
            column * dimension + row
        } else {
            out
        };
        (0..size).map(move |input| {
            let value = hermitian_entry(&coefficients[output], input, dimension, project_imaginary);
            (out, input, value)
        })
    });
    let system = SymbolicExprMatrix::from_triplets(size + 1, size, entries.chain(trace_row))?;
    let one = Expr::integer(1).with_conditions(conditions.iter().cloned());
    let rhs = SymbolicExprMatrix::from_triplets(size + 1, 1, [(size, 0, one)])?;
    let vector = system.solve(&rhs)?;
    unpack_hermitian(&vector, dimension)
}

// The upper triangle stores real parts, the lower triangle the imaginary
// parts of the transposed entries, and the diagonal contains real values.
fn hermitian_entry(
    coefficients: &[Cartesian],
    input: usize,
    dimension: usize,
    project_imaginary: bool,
) -> Expr {
    let (row, column) = (input / dimension, input % dimension);
    let (real, imag) = coefficients[input].parts();
    let (dual_real, dual_imag) = coefficients[column * dimension + row].parts();
    match (row.cmp(&column), project_imaginary) {
        (Ordering::Equal, false) => real.clone(),
        (Ordering::Equal, true) => imag.clone(),
        (Ordering::Less, false) => Expr::add([real.clone(), dual_real.clone()]),
        (Ordering::Less, true) => Expr::add([imag.clone(), dual_imag.clone()]),
        (Ordering::Greater, false) => Expr::add([imag.clone(), negate(dual_imag)]),
        (Ordering::Greater, true) => Expr::add([dual_real.clone(), negate(real)]),
    }
}

fn unpack_hermitian(
    vector: &SymbolicExprMatrix,
    dimension: usize,
) -> Result<SymbolicExprMatrix, SymbolicMatrixError> {
    let mut entries = Vec::with_capacity(dimension * dimension + 1);
    for row in 0..dimension {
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
    SymbolicExprMatrix::from_triplets(dimension, dimension, entries)
}

fn negate(value: &Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value.clone()])
}

pub(super) fn solve_exact(
    coefficients: &[Vec<GaussianRational>],
    dimension: usize,
) -> ExactSteadyState {
    let size = coefficients.len();
    let mut system: Vec<_> = coefficients.to_vec();
    for row in &mut system {
        row.push(GaussianRational::zero());
    }
    let mut trace = vec![GaussianRational::zero(); size + 1];
    for index in 0..dimension {
        trace[index * (dimension + 1)] = GaussianRational::one();
    }
    trace[size] = GaussianRational::one();
    system.push(trace);

    let rank = echelon(&mut system, size);
    if system[rank..].iter().any(|row| !row[size].is_zero()) {
        return ExactSteadyState::Inconsistent;
    }
    if rank != size {
        return ExactSteadyState::NonUnique {
            free_parameters: size - rank,
        };
    }
    let solution = back_substitute(&system[..rank]);
    ExactSteadyState::Unique(
        solution
            .chunks_exact(dimension)
            .map(<[_]>::to_vec)
            .collect(),
    )
}

fn echelon(system: &mut [Vec<GaussianRational>], columns: usize) -> usize {
    let mut rank = 0;
    for column in 0..columns {
        let Some(pivot) = (rank..system.len()).find(|&r| !system[r][column].is_zero()) else {
            continue;
        };
        system.swap(rank, pivot);
        let (upper, lower) = system.split_at_mut(rank + 1);
        let pivot_row = &upper[rank];
        for row in lower.iter_mut().filter(|row| !row[column].is_zero()) {
            let factor = row[column]
                .try_div(&pivot_row[column])
                .expect("pivot is nonzero");
            row[column] = GaussianRational::zero();
            for (value, pivot_value) in row[column + 1..].iter_mut().zip(&pivot_row[column + 1..]) {
                *value = value.clone() - factor.clone() * pivot_value.clone();
            }
        }
        rank += 1;
    }
    rank
}

fn back_substitute(system: &[Vec<GaussianRational>]) -> Vec<GaussianRational> {
    let size = system.len();
    let mut solution = vec![GaussianRational::zero(); size];
    for (column, row) in system.iter().enumerate().rev() {
        let rhs = row[column + 1..size]
            .iter()
            .zip(&solution[column + 1..])
            .fold(row[size].clone(), |rhs, (coefficient, value)| {
                rhs - coefficient.clone() * value.clone()
            });
        solution[column] = rhs
            .try_div(&row[column])
            .expect("full rank gives a pivot in every column");
    }
    solution
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inconsistent_trace_equation_is_not_reported_as_rank_deficient() {
        // Synthetic non-GKSL matrix imposing X=0 alongside Tr(X)=1.
        assert_eq!(
            solve_exact(&[vec![GaussianRational::one()]], 1),
            ExactSteadyState::Inconsistent
        );
    }
}
