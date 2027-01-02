//! Certified fundamental steps for the regular equation. Each column starts
//! with a unit vector at epsilon^0. The coefficient at epsilon^s also acts on
//! every input order p-s, so we never form the expanded block matrix.

use num_bigint::BigInt;
use num_traits::{Signed, Zero};
use symrs_algebra::GaussianRational;
use symrs_algebra::ball::div_ceil;

use super::FlowError;
use super::enclosure::{Ball, Grid};
use super::recurrence::{Recurrence, Term};
use super::resonance::SplitShift;
use crate::flow::frobenius::{Lu, Pivoting};

pub(super) fn transport(
    grid: &Grid,
    rows: &[Vec<Term>],
    order: usize,
    seed: &[Vec<Ball>],
) -> Result<Option<Vec<Vec<Ball>>>, FlowError> {
    let dimension = rows.len();
    let powers = seed.len();
    let Some(tail) = Majorant::new(grid, rows, order)? else {
        return Ok(None);
    };
    let width = seed[0].len() / dimension;
    let mut result = vec![vec![Ball::default(); dimension * width]; powers];
    for column in 0..dimension {
        let range = column * width..(column + 1) * width;
        if seed
            .iter()
            .all(|v| v[range.clone()].iter().all(Ball::is_zero))
        {
            continue;
        }
        let Some(transition) = expansion(grid, rows, order, powers, &tail, Origin::Column(column))?
        else {
            return Ok(None);
        };
        for (s, block) in transition.chunks_exact(dimension).enumerate() {
            symrs_core::check_cancelled()?;
            for (out, input) in result[s..].iter_mut().zip(seed) {
                for (row, factor) in out.chunks_exact_mut(width).zip(block) {
                    if !factor.is_zero() {
                        for (value, entry) in row.iter_mut().zip(&input[range.clone()]) {
                            value.add_product(factor, entry);
                        }
                    }
                }
            }
        }
    }
    for value in result.iter_mut().flatten() {
        *value = grid.finish_product(std::mem::take(value));
    }
    Ok(Some(result))
}

enum Origin<'a> {
    Column(usize),
    Frame(Frame<'a>),
}

struct Frame<'a> {
    recurrence: &'a Recurrence,
    center: &'a GaussianRational,
    log: &'a Ball,
    pivoting: Pivoting,
}

pub(super) fn frame_step(
    grid: &Grid,
    recurrence: &Recurrence,
    order: usize,
    rows: &[Vec<Term>],
    residue: &[Vec<Ball>],
    center: &GaussianRational,
    log: &Ball,
) -> Result<Option<Vec<Ball>>, FlowError> {
    let powers = residue.len();
    let Some(tail) = Majorant::new(grid, rows, order)? else {
        // Shortening the step cannot shrink the constant commutator.
        let constant = rows
            .iter()
            .map(|row| {
                row.iter()
                    .filter(|t| t.lag == 0 && t.epsilon == 0)
                    .cloned()
                    .collect()
            })
            .collect::<Vec<_>>();
        if Majorant::new(grid, &constant, order)?.is_none() {
            return Err(FlowError::Numerical(
                "increase series_order to bound the Frobenius commutator tail".into(),
            ));
        }
        return Ok(None);
    };
    let frame = Frame {
        recurrence,
        center,
        log,
        pivoting: shift_pivoting(&residue[0]),
    };
    expansion(grid, rows, order, powers, &tail, Origin::Frame(frame))
}

fn expansion(
    grid: &Grid,
    rows: &[Vec<Term>],
    order: usize,
    powers: usize,
    tail: &Majorant,
    origin: Origin<'_>,
) -> Result<Option<Vec<Ball>>, FlowError> {
    let dimension = rows.len();
    let storage_error = || FlowError::InvalidInput("Taylor coefficient storage overflow".into());
    let count = (order + 1)
        .checked_mul(powers)
        .and_then(|n| n.checked_mul(dimension))
        .ok_or_else(storage_error)?;
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(count)
        .map_err(|_| storage_error())?;
    coefficients.resize_with(count, Ball::default);
    match origin {
        Origin::Column(column) => coefficients[column] = grid.identity(),
        Origin::Frame(_) => {
            let size = dimension.isqrt();
            for i in 0..size {
                coefficients[i * size + i] = grid.identity();
            }
        }
    }
    // Each layer stores the coefficients of L^m/m!, L=log(x-pole).
    // A regular step and a nonresonant frame need just the first layer.
    let mut layers = vec![coefficients];
    for n in 1..=order {
        let solver = match &origin {
            Origin::Column(_) => Shift::Regular,
            Origin::Frame(frame) => frame_solver(grid, rows, n, frame)?,
        };
        solver.advance(grid, rows, &mut layers, powers, n)?;
    }
    tail.evaluate(grid, rows, &layers, order, powers, &origin)
}

enum Shift {
    Regular,
    Ordinary(Lu<Ball>),
    Split(SplitShift),
}

impl Shift {
    fn advance(
        &self,
        grid: &Grid,
        rows: &[Vec<Term>],
        layers: &mut Vec<Vec<Ball>>,
        powers: usize,
        n: usize,
    ) -> Result<(), FlowError> {
        let dimension = rows.len();
        let divisor = grid.integer_units(if matches!(self, Shift::Regular) { n } else { 1 });
        for p in 0..powers {
            symrs_core::check_cancelled()?;
            let start = (n * powers + p) * dimension;
            let block = start..start + dimension;
            for m in (0..layers.len()).rev() {
                let (lower, upper) = layers.split_at_mut(m + 1);
                let current = &mut lower[m];
                let higher = upper.first();
                for (i, row) in rows.iter().enumerate() {
                    let mut sum = Ball::default();
                    for term in row {
                        if term.epsilon > p || term.lag > n || (term.lag == 0 && term.epsilon == 0)
                        {
                            continue;
                        }
                        let j = n - term.lag;
                        let index = (j * powers + p - term.epsilon) * dimension + term.column;
                        let previous = &current[index];
                        if term.derivative
                            && let Some(next) = higher
                        {
                            sum.add_product(&term.weight, &next[index]);
                        }
                        if previous.is_zero() {
                            continue;
                        }
                        if term.derivative {
                            sum.add_product(&term.weight, &previous.scaled(j));
                        } else {
                            sum.add_product(&term.weight, previous);
                        }
                    }
                    current[start + i] = sum.rescale(&divisor);
                }
                if let Shift::Ordinary(lu) = self {
                    let forcing = &mut current[block.clone()];
                    if let Some(next) = higher {
                        for (value, high) in forcing.iter_mut().zip(&next[block.clone()]) {
                            value.negate();
                            value.add(high);
                            value.negate();
                        }
                    }
                    lu.solve(grid, forcing)?;
                }
            }
            if let Shift::Split(split) = self {
                let mut rhs: Vec<_> = layers
                    .iter_mut()
                    .map(|layer| {
                        layer[block.clone()]
                            .iter_mut()
                            .map(std::mem::take)
                            .collect()
                    })
                    .collect();
                split.solve(grid, &mut rhs)?;
                while layers.len() < rhs.len() {
                    layers.push(vec![Ball::default(); layers[0].len()]);
                }
                for (layer, values) in layers.iter_mut().zip(rhs) {
                    for (dst, value) in layer[block.clone()].iter_mut().zip(values) {
                        *dst = value;
                    }
                }
            }
        }
        Ok(())
    }
}

// For triangular R the two tensor factors act in opposite directions,
// so ad(R) is triangular up to a simultaneous permutation. Diagonal
// elimination avoids interval fill from pivoting on large off-diagonals.
fn shift_pivoting(residue: &[Ball]) -> Pivoting {
    let size = residue.len().isqrt();
    let mut lower = true;
    let mut upper = true;
    for (i, row) in residue.chunks_exact(size).enumerate() {
        lower &= row[i + 1..].iter().all(Ball::is_zero);
        upper &= row[..i].iter().all(Ball::is_zero);
    }
    if lower || upper {
        Pivoting::Diagonal
    } else {
        Pivoting::Partial
    }
}

// All regulator orders at fixed n share the same shift. A missing interval
// pivot is not evidence of resonance; determine the splitting over Q(i).
fn frame_solver(
    grid: &Grid,
    rows: &[Vec<Term>],
    n: usize,
    frame: &Frame<'_>,
) -> Result<Shift, FlowError> {
    let size = rows.len();
    let mut matrix = vec![Ball::default(); size * size];
    for (i, row) in rows.iter().enumerate() {
        for term in row.iter().filter(|t| t.lag == 0 && t.epsilon == 0) {
            matrix[i * size + term.column].add(&term.weight);
        }
        for entry in &mut matrix[i * size..(i + 1) * size] {
            entry.negate();
        }
        matrix[i * size + i].add(&grid.identity().scaled(n));
    }
    if let Some(lu) = Lu::factor_with(grid, matrix, size, &grid.identity(), frame.pivoting)? {
        return Ok(Shift::Ordinary(lu));
    }
    let residue = frame.recurrence.exact_residue(grid, frame.center)?;
    Ok(Shift::Split(SplitShift::new(grid, &residue, n)?))
}

/// Let u[p,i] be the sum of norms of terms N < n <= K in one column.
/// In the cleared recurrence an earlier term j contributes with factor
/// j/n <= 1 for a derivative and 1/n <= 1/(N+1) otherwise. Splitting at N
/// gives u[p] <= b[p] + C[0] u[p] + sum_{s>0} C[s] u[p-s]. All bounds are
/// independent of K, proving absolute convergence as well as a tail bound.
struct Majorant {
    inverse: Vec<Vec<BigInt>>,
    weights: Vec<Vec<BigInt>>,
}

impl Majorant {
    fn new(grid: &Grid, rows: &[Vec<Term>], order: usize) -> Result<Option<Self>, FlowError> {
        let dimension = rows.len();
        let mut matrix = vec![vec![BigInt::zero(); dimension]; dimension];
        let mut weights = Vec::with_capacity(dimension);
        for (i, row) in rows.iter().enumerate() {
            let mut bounds = Vec::with_capacity(row.len());
            for term in row {
                let mut weight = term.weight.norm();
                if !term.derivative {
                    weight = div_ceil(&weight, &(BigInt::from(order) + 1_u32));
                }
                if term.epsilon == 0 {
                    matrix[i][term.column] += &weight;
                }
                bounds.push(weight);
            }
            weights.push(bounds);
        }
        Ok(inverse_bound(grid, matrix)?.map(|inverse| Self { inverse, weights }))
    }

    // Descend through the log layers: their tails are coupled in the same
    // direction as Horner evaluation in divided powers.
    fn evaluate(
        &self,
        grid: &Grid,
        rows: &[Vec<Term>],
        layers: &[Vec<Ball>],
        order: usize,
        powers: usize,
        origin: &Origin<'_>,
    ) -> Result<Option<Vec<Ball>>, FlowError> {
        let dimension = rows.len();
        let mut transition = vec![Ball::default(); dimension * powers];
        let mut upper_tail = Vec::new();
        for (m, layer) in layers.iter().enumerate().rev() {
            let higher = layers
                .get(m + 1)
                .map(|next| (next.as_slice(), upper_tail.as_slice()));
            let remainder = self.remainder(grid, rows, layer, order, powers, higher)?;
            if !grid.accepts_tail(&remainder) {
                return Ok(None);
            }
            for terms in layer.chunks_exact(transition.len()) {
                for (sum, coeff) in transition.iter_mut().zip(terms) {
                    sum.add(coeff);
                }
            }
            for (sum, bound) in transition.iter_mut().zip(&remainder) {
                sum.widen(bound);
            }
            if m > 0
                && let Origin::Frame(Frame { log, .. }) = origin
            {
                for value in &mut transition {
                    *value = grid.product(value, log).rescale(&m.into());
                }
            }
            upper_tail = remainder;
        }
        Ok(Some(transition))
    }

    fn remainder(
        &self,
        grid: &Grid,
        rows: &[Vec<Term>],
        coefficients: &[Ball],
        order: usize,
        powers: usize,
        higher: Option<(&[Ball], &[BigInt])>,
    ) -> Result<Vec<BigInt>, FlowError> {
        let dimension = rows.len();
        let mut tail = Vec::with_capacity(dimension * powers);
        for p in 0..powers {
            symrs_core::check_cancelled()?;
            let mut source = vec![BigInt::zero(); dimension];
            for (i, row) in rows.iter().enumerate() {
                // The log derivative feeds layer m+1 into m. Both the leading
                // derivative and the shifted denominator terms carry 1/n.
                if let Some((_, upper)) = higher {
                    source[i] += div_ceil(&upper[p * dimension + i], &BigInt::from(order + 1));
                }
                for (term, weight) in row.iter().zip(&self.weights[i]) {
                    if term.epsilon > p {
                        continue;
                    }
                    let offset = (p - term.epsilon) * dimension + term.column;
                    let first = (order + 1)
                        .saturating_sub(term.lag)
                        .max(usize::from(term.derivative));
                    let mut mass = BigInt::zero();
                    for j in first..=order {
                        mass += coefficients[j * dimension * powers + offset].norm();
                    }
                    if term.epsilon != 0 {
                        mass += &tail[offset];
                    }
                    source[i] += grid.product_up(weight, &mass);
                    if term.derivative
                        && let Some((coefficients, upper)) = higher
                    {
                        let mut mass = upper[offset].clone();
                        for j in (order + 1).saturating_sub(term.lag)..=order {
                            mass += coefficients[j * dimension * powers + offset].norm();
                        }
                        source[i] +=
                            div_ceil(&grid.product_up(weight, &mass), &BigInt::from(order + 1));
                    }
                }
            }
            for row in &self.inverse {
                let sum: BigInt = row.iter().zip(&source).map(|(a, b)| a * b).sum();
                tail.push(grid.reduce_up(sum));
            }
        }
        Ok(tail)
    }
}

/// Eliminate u <= C u + I b in nonnegative arithmetic. Dividing by a
/// positive 1-C_kk and substituting the resulting upper bound preserves
/// every inequality. If any pivot fails, retry on a shorter step.
fn inverse_bound(
    grid: &Grid,
    mut matrix: Vec<Vec<BigInt>>,
) -> Result<Option<Vec<Vec<BigInt>>>, FlowError> {
    let one = grid.integer_units(1);
    let mut inverse = vec![vec![BigInt::zero(); matrix.len()]; matrix.len()];
    for (i, row) in inverse.iter_mut().enumerate() {
        row[i].clone_from(&one);
    }
    for k in 0..matrix.len() {
        symrs_core::check_cancelled()?;
        let pivot = &one - &matrix[k][k];
        if !pivot.is_positive() {
            return Ok(None);
        }
        matrix[k][k] = BigInt::zero();
        for value in matrix[k].iter_mut().chain(&mut inverse[k]) {
            *value = div_ceil(&(&*value * &one), &pivot);
        }
        for i in 0..matrix.len() {
            let factor = std::mem::take(&mut matrix[i][k]);
            if factor.is_zero() {
                continue;
            }
            for j in 0..matrix.len() {
                let m = grid.product_up(&factor, &matrix[k][j]);
                let v = grid.product_up(&factor, &inverse[k][j]);
                matrix[i][j] += m;
                inverse[i][j] += v;
            }
        }
    }
    Ok(Some(inverse))
}
