//! Binary products of block companion transitions on the certified complex grid.

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};
use symrs_algebra::ball::{ComplexBall, ComplexGrid, ComplexGridBall as G, Error, Result};
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_core::check_cancelled;

use super::recurrence::{Recurrence, matrix_size};
use super::{Matrix, SIZE};

type Block = Vec<Vec<G>>;

/// History stores u_(n-1), ..., u_(n-s), each in divided-log order.
/// Accumulators store h^(k-alpha) y^(k)(h), one column per initial jet.
struct State {
    history: Block,
    sums: Block,
}

pub(super) fn evaluate(
    rec: &Recurrence,
    exponent: Option<&Q>,
    seeds: &Matrix,
    precision: BinaryPrecision,
) -> Result<Matrix> {
    if seeds.len() != rec.seeds {
        return Err(Error::DimensionMismatch);
    }
    let grid = ComplexGrid::new(precision.bits());
    let h = rec.displacement(precision);
    let alpha = exponent.cloned().unwrap_or_default();
    let log = if rec.depth > 1 || !alpha.is_zero() {
        h.ln()?
    } else {
        ComplexBall::zero(precision)
    };
    let mut weights = vec![grid.identity()];
    for i in 1..rec.depth {
        weights.push(
            grid.product(&weights[i - 1], &grid.enclose(&log))
                .rescale(&i.into()),
        );
    }
    let solver = Solver {
        rec,
        grid,
        weights,
        alpha,
    };
    let mut state = solver.prefix(seeds, exponent.is_none(), &h)?;
    solver.sum_tail(&mut state)?;
    let mut scale = if solver.alpha.is_zero() {
        ComplexBall::one(precision)
    } else {
        log.mul(&ComplexBall::from_rationals(
            &solver.alpha,
            &Q::zero(),
            precision,
        ))
        .exp()?
    };
    let mut rows = Vec::with_capacity(rec.order);
    for (k, row) in state.sums.into_iter().enumerate() {
        if k != 0 {
            scale = scale.div(&h)?;
        }
        rows.push(
            row.iter()
                .map(|value| Ok(solver.grid.rectangle(value, precision)?.mul(&scale)))
                .collect::<Result<_>>()?,
        );
    }
    Ok(rows)
}

struct Solver<'a> {
    rec: &'a Recurrence,
    grid: ComplexGrid,
    weights: Vec<G>,
    alpha: Q,
}

impl Solver<'_> {
    fn prefix(&self, seeds: &Matrix, ordinary: bool, h: &ComplexBall) -> Result<State> {
        let width = seeds[0].len();
        let size = self.rec.lags().checked_mul(self.rec.depth).ok_or(SIZE)?;
        matrix_size(size, width)?;
        let mut state = State {
            history: vec![vec![G::default(); width]; size],
            sums: vec![vec![G::default(); width]; self.rec.order],
        };
        let mut index = 0;
        let mut power = self.grid.identity();
        let step = self.grid.enclose(h);
        for n in 0..self.rec.start {
            check_cancelled()?;
            let (free, mut next) = self.next(n, &state)?;
            for row in &mut next[..free] {
                for (u, c) in row.iter_mut().zip(&seeds[index]) {
                    *u = self.grid.product(&power, &self.grid.enclose(c));
                }
                index += 1;
            }
            self.accumulate(n, &mut state, next);
            if index < seeds.len() {
                power = self.grid.product(&power, &step);
                if ordinary {
                    power = power.rescale(&(n + 1).into());
                }
            }
        }
        Ok(state)
    }

    fn sum_tail(&self, state: &mut State) -> Result<()> {
        let peak = state
            .history
            .iter()
            .flatten()
            .map(G::norm)
            .max()
            .unwrap_or_default();
        if peak.is_zero() {
            return Ok(());
        }
        let start = self.rec.start;
        let size = state.history.len();
        // At n>=start, ||u_n|| <= peak * 2^-(n-start+1). Derivative k
        // costs at most (n + |alpha| + r)^k, so successive majorant terms
        // have ratio <= exp(1/4)/2 < 2/3. Include the log projection norm.
        let weight: BigInt = self.weights.iter().map(G::norm).sum();
        let amplitude = self.grid.product_up(&peak, &weight) * 3usize;
        let mut length = usize::try_from(amplitude.bits()).map_err(|_| SIZE)?;
        let end = loop {
            check_cancelled()?;
            let end = start.checked_add(length).ok_or(SIZE)?;
            let base = BigInt::from(end) + self.alpha.abs().ceil().to_integer() + self.rec.order;
            let bound = &amplitude * num_traits::pow(base, self.rec.order - 1);
            let bits = usize::try_from(bound.bits()).map_err(|_| SIZE)?;
            if bits <= length {
                break end;
            }
            length = bits;
        };
        if length > size && size <= length / size {
            matrix_size(size, size)?;
            let product = self.split(start, end)?;
            add_product(&self.grid, &mut state.sums, &product.sums, &state.history)?;
        } else {
            self.advance(start, end, state)?;
        }
        for value in state.sums.iter_mut().flatten() {
            value.widen(&BigInt::one());
        }
        Ok(())
    }

    /// (H₂,S₂)∘(H₁,S₁) = (H₂ H₁, S₁ + S₂ H₁). The identity block
    /// carrying the old partial sums is implicit throughout the product tree.
    fn split(&self, begin: usize, end: usize) -> Result<State> {
        let size = self.rec.lags() * self.rec.depth;
        if end - begin <= size {
            let mut state = State {
                history: vec![vec![G::default(); size]; size],
                sums: vec![vec![G::default(); size]; self.rec.order],
            };
            for (i, row) in state.history.iter_mut().enumerate() {
                row[i] = self.grid.identity();
            }
            self.advance(begin, end, &mut state)?;
            return Ok(state);
        }
        let middle = begin + (end - begin) / 2;
        let mut left = self.split(begin, middle)?;
        let right = self.split(middle, end)?;
        add_product(&self.grid, &mut left.sums, &right.sums, &left.history)?;
        let mut history = vec![vec![G::default(); size]; size];
        add_product(&self.grid, &mut history, &right.history, &left.history)?;
        Ok(State {
            history,
            sums: left.sums,
        })
    }

    fn advance(&self, begin: usize, end: usize, state: &mut State) -> Result<()> {
        for n in begin..end {
            check_cancelled()?;
            let (_, next) = self.next(n, state)?;
            self.accumulate(n, state, next);
        }
        Ok(())
    }

    /// If P₀(n+δ) = δ^m A(δ), solve triangularly for terms of log-degree
    /// at least m, leaving the first m free. Each resonance increases the maximum
    /// possible log-degree by its multiplicity.
    fn next(&self, n: usize, state: &State) -> Result<(usize, Block)> {
        let (free, rows) = self.rec.at(n, &self.grid);
        let depth = self.rec.depth;
        let mut next = vec![vec![G::default(); state.sums[0].len()]; depth];
        for i in (free..depth).rev() {
            let (low, high) = next.split_at_mut(i + 1);
            for (column, x) in low[i].iter_mut().enumerate() {
                let mut rhs = G::default();
                for (coeffs, history) in rows[1..].iter().zip(state.history.chunks_exact(depth)) {
                    for (a, row) in coeffs.iter().zip(&history[i - free..]) {
                        rhs.add_product(a, &row[column]);
                    }
                }
                for (a, row) in rows[0][1..].iter().zip(high.iter()) {
                    rhs.add_product(a, &row[column]);
                }
                rhs.negate();
                *x = self
                    .grid
                    .quotient(&self.grid.finish_product(rhs), &rows[0][0])
                    .ok_or(Error::NoCertificate)?;
            }
        }
        Ok((free, next))
    }

    fn accumulate(&self, n: usize, state: &mut State, next: Block) {
        let depth = self.rec.depth;
        let mut weights = self.weights.clone();
        for (k, row) in state.sums.iter_mut().enumerate() {
            for (col, sum) in row.iter_mut().enumerate() {
                let mut contribution = G::default();
                for (w, term) in weights.iter().zip(&next) {
                    contribution.add_product(w, &term[col]);
                }
                sum.add(&self.grid.finish_product(contribution));
            }
            if k + 1 < self.rec.order {
                let factor = self.grid.point(
                    &(&self.alpha + BigInt::from(n) - BigInt::from(k)),
                    &Q::zero(),
                );
                for i in (0..depth).rev() {
                    weights[i] = self.grid.product(&weights[i], &factor);
                    if i != 0 {
                        let (lo, hi) = weights.split_at_mut(i);
                        hi[0].add(&lo[i - 1]);
                    }
                }
            }
        }
        if !state.history.is_empty() {
            state.history.rotate_right(depth);
            for (row, v) in state.history.iter_mut().zip(next) {
                *row = v;
            }
        }
    }
}

fn add_product(grid: &ComplexGrid, sum: &mut Block, left: &Block, right: &Block) -> Result<()> {
    for (row, factors) in sum.iter_mut().zip(left) {
        check_cancelled()?;
        for (col, entry) in row.iter_mut().enumerate() {
            let mut acc = G::default();
            for (a, b) in factors.iter().zip(right) {
                acc.add_product(a, &b[col]);
            }
            entry.add(&grid.finish_product(acc));
        }
    }
    Ok(())
}
