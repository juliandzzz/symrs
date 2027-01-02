//! Exact Fitting splitting of a singular Frobenius shift, used only when
//! interval elimination cannot certify an ordinary pivot.

use std::convert::Infallible;

use symrs_algebra::GaussianRational as Q;
use symrs_algebra::linear::{
    DenseMatrix,
    exact_field::{self, FieldError},
};

use super::{Ball, FlowError, Grid};

pub(super) struct SplitShift {
    inverse: Vec<Ball>,
    projector: Vec<Ball>,
    shift: Vec<Ball>,
    index: usize,
}

impl SplitShift {
    pub(super) fn new(grid: &Grid, residue: &[Q], degree: usize) -> Result<Self, FlowError> {
        split(grid, residue, degree).map_err(|error| match error {
            FieldError::Cancelled(reason) => FlowError::Cancelled(reason),
            other => FlowError::Numerical(format!("Frobenius shift at degree {degree}: {other}")),
        })
    }

    // (M + d/dL)u = f in divided powers L^m/m!. On the stable image solve
    // backwards. On the generalized kernel integrate forwards from Pu(0)=0;
    // nilpotence terminates the recurrence even for a nontrivial Jordan chain.
    pub(super) fn solve(&self, grid: &Grid, rhs: &mut Vec<Vec<Ball>>) -> Result<(), FlowError> {
        while rhs.last().is_some_and(|v| v.iter().all(Ball::is_zero)) {
            rhs.pop();
        }
        let Some(first) = rhs.first() else {
            return Ok(());
        };
        let mut kernel = vec![Ball::default(); first.len()];
        let mut logs = Vec::with_capacity(rhs.len());
        for forcing in rhs.iter() {
            symrs_core::check_cancelled()?;
            let mut next = apply(grid, &self.projector, forcing);
            subtract(&mut next, apply(grid, &self.shift, &kernel));
            logs.push(kernel);
            kernel = next;
        }
        let mut higher = vec![Ball::default(); kernel.len()];
        for forcing in rhs.iter_mut().rev() {
            subtract(forcing, higher);
            higher = apply(grid, &self.inverse, forcing);
            forcing.clone_from(&higher);
        }
        for (vector, log) in rhs.iter_mut().zip(logs) {
            for (dst, value) in vector.iter_mut().zip(log) {
                dst.add(&value);
            }
        }
        for _ in 0..self.index {
            symrs_core::check_cancelled()?;
            if kernel.iter().all(Ball::is_zero) {
                break;
            }
            let mut next = apply(grid, &self.shift, &kernel);
            for value in &mut next {
                value.negate();
            }
            rhs.push(kernel);
            kernel = next;
        }
        Ok(())
    }
}

fn apply(grid: &Grid, matrix: &[Ball], vector: &[Ball]) -> Vec<Ball> {
    matrix
        .chunks_exact(vector.len())
        .map(|row| {
            let mut sum = Ball::default();
            for (a, x) in row.iter().zip(vector) {
                if !a.is_zero() && !x.is_zero() {
                    sum.add_product(a, x);
                }
            }
            grid.finish_product(sum)
        })
        .collect()
}

fn subtract(left: &mut [Ball], right: Vec<Ball>) {
    for (a, mut b) in left.iter_mut().zip(right) {
        b.negate();
        a.add(&b);
    }
}

// At the first stable rank, V spans im M^k and K spans ker M^k. Solve
// D [MV K] = [V 0] and P [MV K] = [0 K] together for the inverse on
// the image and the kernel projector. No rank decision uses rounded entries.
fn split(grid: &Grid, residue: &[Q], degree: usize) -> Result<SplitShift, FieldError<Infallible>> {
    let dim = residue.len();
    let size = dim.isqrt();
    let shift = DenseMatrix::from_fn(dim, dim, |i, j| {
        let mut value = if i == j {
            Q::from_integer(degree)
        } else {
            Q::zero()
        };
        if i % size == j % size {
            value = value - residue[i / size * size + j / size].clone();
        }
        if i / size == j / size {
            value = value + residue[j % size * size + i % size].clone();
        }
        value
    })?;
    let mut power =
        DenseMatrix::from_fn(dim, dim, |i, j| if i == j { Q::one() } else { Q::zero() })?;
    let mut pivots: Vec<_> = (0..dim).collect();
    for index in 0..=dim {
        symrs_core::check_cancelled()?;
        let next = DenseMatrix::from_fn(dim, dim, |i, j| {
            (0..dim)
                .filter(|&k| !shift[(i, k)].is_zero() && !power[(k, j)].is_zero())
                .fold(Q::zero(), |sum, k| sum + &shift[(i, k)] * &power[(k, j)])
        })?;
        let basis = exact_field::rref(&next)?.pivots;
        if basis.len() < pivots.len() {
            power = next;
            pivots = basis;
            continue;
        }
        let rank = pivots.len();
        let kernel = exact_field::nullspace(&power)?;
        let change = DenseMatrix::from_fn(dim, dim, |i, j| {
            if i < rank {
                next[(j, pivots[i])].clone()
            } else {
                kernel[i - rank][j].clone()
            }
        })?;
        let rhs = DenseMatrix::from_fn(dim, 2 * dim, |i, j| match (i < rank, j < dim) {
            (true, true) => power[(j, pivots[i])].clone(),
            (false, false) => kernel[i - rank][j - dim].clone(),
            _ => Q::zero(),
        })?;
        let maps = exact_field::solve(&change, &rhs)?
            .ok_or(FieldError::NonUnit)?
            .transpose();
        let enclose = |values: &[Q]| values.iter().map(|value| grid.gaussian(value)).collect();
        let (inverse, projector) = maps.as_slice().split_at(dim * dim);
        return Ok(SplitShift {
            inverse: enclose(inverse),
            projector: enclose(projector),
            shift: enclose(shift.as_slice()),
            index,
        });
    }
    unreachable!("rank stabilizes by the dimension of the shift")
}
