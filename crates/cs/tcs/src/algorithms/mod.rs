//! Exact factor-revealing LPs for online algorithms and weighted set cover.
//! All LPs use SymRS standard form: maximize `c·x` subject to `Ax=b`, `x≥0`.
//! An optimum certifies the specified model; in particular a relaxation for
//! one distribution of matching instances is not a finite-size guarantee for RANKING.

pub mod asymptotics;
pub mod probability;

pub use asymptotics::*;
pub use probability::*;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::math::{
    LinearProgramLimits, LinearProgramOutcome, OptimalityCertificate, StandardFormLinearProgram,
};

use crate::{TcsError, TcsLimits};

/// Returns a primal point and dual multipliers after independently checking both
/// feasibility conditions and the equality of their exact objective values.
pub fn certify_competitive_ratio(
    model: &StandardFormLinearProgram,
    limits: LinearProgramLimits,
) -> Result<OptimalityCertificate, TcsError> {
    let outcome = model.solve_with_limits(limits)?;
    if !model.verify_outcome_with_limits(&outcome, limits)? {
        return Err(TcsError::InvalidCertificate("simplex optimality witness"));
    }
    match outcome {
        LinearProgramOutcome::Optimal(certificate) => Ok(certificate),
        LinearProgramOutcome::Infeasible(_) => {
            Err(TcsError::InvalidInput("infeasible factor-revealing LP"))
        }
        LinearProgramOutcome::Unbounded(_) => {
            Err(TcsError::InvalidInput("unbounded factor-revealing LP"))
        }
    }
}

/// Worst season for the deterministic skier who rents for `B−1` days and buys on
/// day `B`. Rent is one per day. Seasons `1..=B` suffice because later seasons
/// have the same cost and offline optimum as day `B`. The ratio `(2B−1)/B` is
/// best deterministic: buying earlier is worse on the purchase day, later is worse on a long season.
pub fn deterministic_ski_rental(
    buy_cost: usize,
    limits: TcsLimits,
) -> Result<StandardFormLinearProgram, TcsError> {
    require_positive_size(buy_cost, &limits)?;
    limits.require_matrix(1, buy_cost)?;
    let costs = (1..=buy_cost)
        .map(|h| ski_ratio(buy_cost, buy_cost, h))
        .collect();
    Ok(StandardFormLinearProgram::new(
        vec![vec![BigRational::one(); buy_cost]],
        vec![BigRational::one()],
        costs,
    )?)
}

/// Discrete randomized ski rental against an oblivious adversary. Primal columns
/// are adversarial season probabilities (days `1..B−1`, then an indefinitely
/// long season), the guaranteed ratio, and B slacks. Dual multipliers after
/// the normalization row give probabilities for purchase days `1..=B` at optimum.
/// For the adversary here a later purchase is dominated by day B. Conversely,
/// against these B policies every season of length ≥ B has the long-season payoff.
pub fn randomized_ski_rental(
    buy_cost: usize,
    limits: TcsLimits,
) -> Result<StandardFormLinearProgram, TcsError> {
    let (mut matrix, mut rhs, mut objective) = packing_table(buy_cost, &limits)?;
    matrix[0][..buy_cost].fill(BigRational::one());
    rhs[0] = BigRational::one();
    objective[buy_cost] = BigRational::one();
    for (policy, row) in matrix.iter_mut().skip(1).enumerate() {
        for (h, entry) in row[..buy_cost].iter_mut().enumerate() {
            *entry = -ski_ratio(buy_cost, policy + 1, h + 1);
        }
        row[buy_cost] = BigRational::one();
        row[buy_cost + 1 + policy] = BigRational::one();
    }
    Ok(StandardFormLinearProgram::new(matrix, rhs, objective)?)
}

/// Tight greedy charge bound per optimal set of size `n` and weight one. When
/// k of its elements remain, the charge for the next element is ≤ 1/k. The
/// singleton sets of weights `1/n,…,1` alongside the unit set realize equality
/// under worst-case tie breaking. (For strict tie breaking the bound is a supremum.)
pub fn greedy_set_cover(
    n: usize,
    limits: TcsLimits,
) -> Result<StandardFormLinearProgram, TcsError> {
    require_positive_size(n, &limits)?;
    let cols = n
        .checked_mul(2)
        .ok_or(TcsError::LimitExceeded("LP columns"))?;
    limits.require_matrix(n, cols)?;
    let mut matrix = vec![vec![BigRational::zero(); cols]; n];
    let mut objective = vec![BigRational::zero(); cols];
    objective[..n].fill(BigRational::one());
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] = integer(i + 1);
        row[n + i] = BigRational::one();
    }
    Ok(StandardFormLinearProgram::new(
        matrix,
        vec![BigRational::one(); n],
        objective,
    )?)
}

/// Karp–Vazirani–Vazirani nested-neighborhood hard distribution. The next
/// online vertex sees k remaining offline vertices, then one uniformly random
/// remaining vertex expires. If the expected new matching mass is z_k, symmetry
/// of expiration makes the surviving free fraction decrease by z_k/k. Thus
/// `0≤z_k≤1` and `sum z_k/k ≤ 1`. Maximize `sum z_k/n`. This harmonic LP is
/// tight for divisible capacity (use equal allocations); it is an *upper*
/// bound for integral online matching, tending to `1−1/e`.
pub fn online_matching_harmonic(
    n: usize,
    limits: TcsLimits,
) -> Result<StandardFormLinearProgram, TcsError> {
    let (mut matrix, mut rhs, mut objective) = packing_table(n, &limits)?;
    rhs.fill(BigRational::one());
    for k in 1..=n {
        matrix[0][k - 1] = integer(k).recip();
        matrix[k][k - 1] = BigRational::one();
        matrix[k][n + k] = BigRational::one();
    }
    matrix[0][n] = BigRational::one();
    objective[..n].fill(integer(n).recip());
    Ok(StandardFormLinearProgram::new(matrix, rhs, objective)?)
}

/// Exact *integral* online matching optimum for the random nested-neighborhood
/// distribution. Occupancy states `(k,u)` count the `u` available neighbors out
/// of `k` active vertices. LP flow chooses skip or match before the random expiration.
/// The offline optimum is `n`. This is not a claim about all input distributions.
pub fn online_matching_nested(
    n: usize,
    limits: TcsLimits,
) -> Result<StandardFormLinearProgram, TcsError> {
    require_positive_size(n, &limits)?;
    let states = n
        .checked_add(3)
        .and_then(|b| n.checked_mul(b))
        .ok_or(TcsError::LimitExceeded("occupancy states"))?
        / 2;
    limits.require_states(states)?;
    let cols = states
        .checked_mul(2)
        .ok_or(TcsError::LimitExceeded("occupancy actions"))?
        - n;
    limits.require_matrix(states, cols)?;
    let mut matrix = vec![vec![BigRational::zero(); cols]; states];
    let mut objective = vec![BigRational::zero(); cols];
    let mut rhs = vec![BigRational::zero(); states];
    rhs[states - 1] = BigRational::one();
    let mut col = 0;
    for k in 1..=n {
        for free in 0..=k {
            for matched in 0..=usize::from(free > 0) {
                matrix[occupancy(k, free)][col] = BigRational::one();
                if matched == 1 {
                    objective[col] = integer(n).recip();
                }
                if k > 1 {
                    let available = free - matched;
                    let lose = BigRational::new(available.into(), k.into());
                    if available > 0 {
                        matrix[occupancy(k - 1, available - 1)][col] = -&lose;
                    }
                    if available < k {
                        matrix[occupancy(k - 1, available)][col] = lose - BigRational::one();
                    }
                }
                col += 1;
            }
        }
    }
    Ok(StandardFormLinearProgram::new(matrix, rhs, objective)?)
}

type StandardTable = (Vec<Vec<BigRational>>, Vec<BigRational>, Vec<BigRational>);

fn packing_table(n: usize, limits: &TcsLimits) -> Result<StandardTable, TcsError> {
    require_positive_size(n, limits)?;
    let cols = n
        .checked_mul(2)
        .and_then(|x| x.checked_add(1))
        .ok_or(TcsError::LimitExceeded("LP columns"))?;
    limits.require_matrix(n + 1, cols)?;
    Ok((
        vec![vec![BigRational::zero(); cols]; n + 1],
        vec![BigRational::zero(); n + 1],
        vec![BigRational::zero(); cols],
    ))
}

fn require_positive_size(n: usize, limits: &TcsLimits) -> Result<(), TcsError> {
    if n == 0 {
        return Err(TcsError::InvalidInput("model size must be positive"));
    }
    limits.require_states(n)
}

fn ski_ratio(cost: usize, day: usize, horizon: usize) -> BigRational {
    if horizon < day {
        return BigRational::one();
    }
    (integer(cost) + integer(day - 1)) / integer(horizon.min(cost))
}

fn occupancy(k: usize, free: usize) -> usize {
    (k - 1) * (k + 2) / 2 + free
}

fn integer(n: usize) -> BigRational {
    BigRational::from_integer(n.into())
}

#[cfg(test)]
mod tests;
