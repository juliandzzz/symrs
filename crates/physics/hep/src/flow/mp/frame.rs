//! Unit-normalized matrix germs at fixed regular singularities. The log-polynomial
//! factor H is itself a regular-singular system on matrix entries. Its lifted
//! recurrence and the ordinary transport use the same infinite-tail proof.

use num_bigint::BigInt;
use num_traits::{One, Zero};
use symrs_algebra::GaussianRational;
use symrs_algebra::ball::{ComplexBall, RealBall};

use super::matrix::{check_storage, identity, multiply};
use super::recurrence::{Center, Term};
use super::{Ball, Complex, FlowError, Grid, MpIntegralEvaluator, State, transition};

impl MpIntegralEvaluator {
    pub(super) fn start_frame(
        &self,
        state: &mut State,
        center: &GaussianRational,
        step: &Complex,
        winding: i64,
    ) -> Result<bool, FlowError> {
        let grid = &self.grid;
        let size = self.dimension;
        let powers = state.values.len();
        let order = self.options.series_order;
        check_storage(&[size, size, size, size])?;
        let rows = self.recurrence.translate(
            grid,
            Center::Pole(center),
            &grid.point(step),
            order,
            powers,
        )?;
        let residue = residue_jet(grid, &rows, powers)?;
        let lifted = lift(grid, &rows, &residue)?;
        let log = branch_log(grid, step, winding)?;
        let Some(germ) = transition::frame_step(
            grid,
            &self.recurrence,
            order,
            &lifted,
            &residue,
            center,
            &log,
        )?
        else {
            return Ok(false);
        };
        let germ = germ
            .chunks_exact(size * size)
            .map(<[Ball]>::to_vec)
            .collect::<Vec<_>>();
        let factor = matrix_power(grid, size, residue, &log)?;
        state.values = multiply(grid, size, &germ, &factor)?;
        Ok(true)
    }
}

// At the origin, (1 - d_i) R_ij = B_ij, with d_i(0,0)=0. The sign of
// d agrees with Term: all non-leading derivative terms are on the right.
fn residue_jet(
    grid: &Grid,
    rows: &[Vec<Term>],
    powers: usize,
) -> Result<Vec<Vec<Ball>>, FlowError> {
    let size = rows.len();
    let mut result = vec![vec![Ball::default(); size * size]; powers];
    for p in 0..powers {
        symrs_core::check_cancelled()?;
        let (previous, current) = result.split_at_mut(p);
        for (i, row) in rows.iter().enumerate() {
            let entries = &mut current[0][i * size..(i + 1) * size];
            for term in row.iter().filter(|term| term.lag == 0 && term.epsilon <= p) {
                if term.derivative {
                    let input = &previous[p - term.epsilon][i * size..(i + 1) * size];
                    for (dst, src) in entries.iter_mut().zip(input) {
                        dst.add(&grid.product(&term.weight, src));
                    }
                } else if term.epsilon == p {
                    entries[term.column].add(&term.weight);
                }
            }
        }
    }
    Ok(result)
}

// Substitute Y=H exp(R log z) in (1-d) zY′=B Y. In row-major coordinates
// z H′ = B H + d z H′ + (d-1) H R. Crucially this is right multiplication
// by R, including the derivative-denominator contributions at every ε order.
fn lift(
    grid: &Grid,
    rows: &[Vec<Term>],
    residue: &[Vec<Ball>],
) -> Result<Vec<Vec<Term>>, FlowError> {
    let size = rows.len();
    let mut lifted = Vec::with_capacity(size * size);
    for (i, row) in rows.iter().enumerate() {
        for j in 0..size {
            symrs_core::check_cancelled()?;
            let mut terms = Vec::new();
            for term in row {
                terms.push(Term {
                    column: term.column * size + j,
                    ..term.clone()
                });
            }
            let minus_one = Term {
                column: i,
                derivative: true,
                epsilon: 0,
                lag: 0,
                weight: {
                    let mut weight = grid.identity();
                    weight.negate();
                    weight
                },
            };
            for d in std::iter::once(&minus_one).chain(row.iter().filter(|t| t.derivative)) {
                for (s, block) in residue.iter().take(residue.len() - d.epsilon).enumerate() {
                    for k in 0..size {
                        let r = &block[k * size + j];
                        if !r.is_zero() {
                            terms.push(Term {
                                column: i * size + k,
                                derivative: false,
                                epsilon: d.epsilon + s,
                                lag: d.lag,
                                weight: grid.product(&d.weight, r),
                            });
                        }
                    }
                }
            }
            // Collect coefficients before taking absolute values. In particular
            // ad(R + c I) = ad(R); a large scalar offset must not obstruct the
            // majorant proof or force a higher series order.
            let key = |t: &Term| (t.lag, t.epsilon, t.column, t.derivative);
            terms.sort_unstable_by_key(key);
            terms.dedup_by(|next, current| {
                if key(next) != key(current) {
                    return false;
                }
                current.weight.add(&next.weight);
                true
            });
            terms.retain(|t| !t.weight.is_zero());
            lifted.push(terms);
        }
    }
    Ok(lifted)
}

fn branch_log(grid: &Grid, step: &Complex, winding: i64) -> Result<Ball, FlowError> {
    let mut logarithm = ComplexBall::from_high_precision(step).ln()?;
    if winding != 0 {
        let precision = step.precision();
        let turns = RealBall::from_rational(&(BigInt::from(winding) * 2i32).into(), precision);
        let phase = RealBall::pi(precision)?.mul(&turns);
        logarithm = ComplexBall::new(logarithm.real().clone(), logarithm.imaginary().add(&phase));
    }
    Ok(grid.enclose(&logarithm))
}

/// Scaling and squaring in the truncated ε algebra. Use the maximum row
/// sum over *all* powers, a submultiplicative norm even for noncommuting jets.
fn matrix_power(
    grid: &Grid,
    size: usize,
    mut argument: Vec<Vec<Ball>>,
    log: &Ball,
) -> Result<Vec<Vec<Ball>>, FlowError> {
    for value in argument.iter_mut().flatten() {
        *value = grid.product(value, log);
    }
    let mut squarings = 0;
    let one = grid.integer_units(1);
    while row_norm(&argument, size) * 2 > one {
        symrs_core::check_cancelled()?;
        for value in argument.iter_mut().flatten() {
            *value = std::mem::take(value).rescale(&2.into());
        }
        squarings += 1;
    }
    // ||A|| <= 1/2 implies sum_{k>n} ||A^k/k!|| <= 1/(2^n (n+1)!).
    let mut sum = identity(grid, size, argument.len());
    let mut term = sum.clone();
    let mut denominator = BigInt::one();
    for n in 1usize.. {
        term = multiply(grid, size, &term, &argument)?;
        if term.iter().flatten().all(Ball::is_zero) {
            break;
        }
        for (entry, coefficient) in sum.iter_mut().flatten().zip(term.iter_mut().flatten()) {
            *coefficient = std::mem::take(coefficient).rescale(&n.into());
            entry.add(coefficient);
        }
        denominator *= 2 * (n + 1);
        if denominator >= one {
            let unit = BigInt::one();
            for entry in sum.iter_mut().flatten() {
                entry.widen(&unit);
            }
            break;
        }
    }
    for _ in 0..squarings {
        sum = multiply(grid, size, &sum, &sum)?;
    }
    Ok(sum)
}

fn row_norm(matrix: &[Vec<Ball>], size: usize) -> BigInt {
    let mut bounds = vec![BigInt::zero(); size];
    for coefficient in matrix {
        for (bound, row) in bounds.iter_mut().zip(coefficient.chunks_exact(size)) {
            *bound += row.iter().map(Ball::norm).sum::<BigInt>();
        }
    }
    bounds.into_iter().max().expect("nonempty system")
}
