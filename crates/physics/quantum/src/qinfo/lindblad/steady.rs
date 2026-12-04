use symrs_algebra::GaussianRational;

use super::ExactSteadyState;

pub(super) fn solve(coefficients: &[Vec<GaussianRational>], dimension: usize) -> ExactSteadyState {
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
            solve(&[vec![GaussianRational::one()]], 1),
            ExactSteadyState::Inconsistent
        );
    }
}
