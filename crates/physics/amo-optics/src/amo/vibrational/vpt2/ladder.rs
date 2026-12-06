use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_core::Expr;

use super::super::{Result, VibrationalError};

pub(super) type State = Vec<u16>;

#[derive(Clone, Debug)]
pub(super) struct Monomial {
    powers: Vec<(usize, u32)>,
    coefficient: Expr,
}

impl Monomial {
    pub(super) fn new(indices: &[usize], derivative: Expr, frequencies: &[BigRational]) -> Self {
        let mut powers = Vec::new();
        let mut divisor = BigRational::one();
        for group in indices.chunk_by(|x, y| x == y) {
            let mode = group[0];
            let power = group.len() as u32;
            let factorial: BigInt = (1..=power).map(BigInt::from).product();
            let twice = &frequencies[mode] * BigInt::from(2);
            divisor *= twice.pow((power / 2) as i32) * factorial;
            powers.push((mode, power));
        }
        Self {
            powers,
            coefficient: derivative * Expr::from_normalized_rational(divisor.recip()),
        }
    }
}

pub(super) struct LadderBudget(usize);

impl LadderBudget {
    pub(super) fn new(steps: usize) -> Self {
        Self(steps)
    }

    pub(super) fn step(&mut self) -> Result<()> {
        self.0 = self
            .0
            .checked_sub(1)
            .ok_or(VibrationalError::Limit("VPT2 ladder operations"))?;
        Ok(())
    }
}

/// Uses the unnormalized ladder `(a† + a)|n⟩ = |n+1⟩ + n|n−1⟩`.
/// A target fixes the powers mod 2 in each mode, so the common missing
/// `(2ω)^(-1/2)` factors are restored only after squaring the amplitude.
pub(super) fn accumulated_transitions(
    terms: &[Monomial],
    state: &[u16],
    diagonal_only: bool,
    budget: &mut LadderBudget,
) -> Result<BTreeMap<State, Expr>> {
    let mut total = BTreeMap::new();
    for term in terms {
        budget.step()?;
        if diagonal_only && term.powers.iter().any(|&(_, power)| power % 2 != 0) {
            continue;
        }
        let mut paths = BTreeMap::from([(state.to_vec(), BigInt::one())]);
        for &(mode, power) in &term.powers {
            for _ in 0..power {
                paths = ladder_step(paths, mode, budget)?;
            }
        }
        for (target, weight) in paths {
            if !diagonal_only || target == state {
                *total.entry(target).or_insert_with(|| Expr::integer(0)) +=
                    &term.coefficient * Expr::integer(weight);
            }
        }
    }
    Ok(total)
}

/// Ratio of the norms squared of two unnormalized occupation states.
pub(super) fn factorial_ratio(state: &[u16], target: &State) -> BigRational {
    let mut numerator = BigInt::one();
    let mut denominator = BigInt::one();
    for (&n, &m) in state.iter().zip(target) {
        if n < m {
            numerator *= ((n + 1)..=m).map(BigInt::from).product::<BigInt>();
        } else if m < n {
            denominator *= ((m + 1)..=n).map(BigInt::from).product::<BigInt>();
        }
    }
    BigRational::new(numerator, denominator)
}

fn ladder_step(
    paths: BTreeMap<State, BigInt>,
    mode: usize,
    budget: &mut LadderBudget,
) -> Result<BTreeMap<State, BigInt>> {
    let mut next = BTreeMap::<State, BigInt>::new();
    for (state, weight) in paths {
        budget.step()?;
        let n = state[mode];
        let mut raised = state.clone();
        raised[mode] = n
            .checked_add(1)
            .ok_or(VibrationalError::Limit("VPT2 ladder occupations"))?;
        *next.entry(raised).or_default() += &weight;
        if n != 0 {
            let mut lowered = state;
            lowered[mode] = n - 1;
            *next.entry(lowered).or_default() += weight * BigInt::from(n);
        }
    }
    Ok(next)
}
