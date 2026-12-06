use num_rational::BigRational as Q;
use num_traits::{One, Signed, Zero};
use symrs::{Expr, ln};

use super::{RlError, in_unit_interval, unit_mass};

/// Extended-real result for discrete Kullback–Leibler divergence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Divergence {
    Finite(Expr),
    PositiveInfinity,
}

/// `D_KL(p || q)` in nats on a common finite alphabet; zero-mass terms are omitted.
pub fn discrete_kl(p: &[Q], q: &[Q]) -> Result<Divergence, RlError> {
    validate_pair(p, q)?;
    Ok(kl(p, q))
}

/// Exact total variation distance on a common finite alphabet.
pub fn total_variation(p: &[Q], q: &[Q]) -> Result<Q, RlError> {
    validate_pair(p, q)?;
    Ok(variation(p, q))
}

/// Pinsker's `2 TV(p,q)^2 <= D_KL(p || q)` (natural logarithms).
/// Returns the rational lower bound on KL, also valid when KL is infinite.
pub fn pinsker_kl_lower_bound(p: &[Q], q: &[Q]) -> Result<Q, RlError> {
    validate_pair(p, q)?;
    let tv = variation(p, q);
    Ok((&tv + &tv) * tv)
}

/// A suboptimal Bernoulli arm's exact logarithmic coefficients.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BernoulliLaiRobbinsBound {
    gap: Q,
    pulls_per_log_rounds: Expr,
}

impl BernoulliLaiRobbinsBound {
    /// Lower bound on `liminf E[N_arm(T)] / ln T`.
    pub fn pulls_per_log_rounds(&self) -> &Expr {
        &self.pulls_per_log_rounds
    }

    /// This arm's contribution to the lower bound on `liminf E[regret(T)] / ln T`.
    pub fn regret_per_log_rounds(&self) -> Expr {
        Expr::mul([
            Expr::from_normalized_rational(self.gap.clone()),
            self.pulls_per_log_rounds.clone(),
        ])
    }
}

/// Lai–Robbins lower-bound coefficient for one suboptimal arm in a stochastic
/// Bernoulli bandit with independent i.i.d. draws per arm and a uniformly efficient
/// strategy (`o(T^a)` expected regret for every `a>0` and every instance).
/// When `p < best < 1`, the infimum of `KL(Bern(p) || Bern(q))` over better
/// alternative means `q > best` is obtained in the limit `q` decreasing to `best`.
/// This supplies no finite-time bound and does not apply the formula at `best = 1`.
/// Summing the regret contribution over all suboptimal arms gives the instance lower bound.
pub fn bernoulli_lai_robbins(p: &Q, best: &Q) -> Result<BernoulliLaiRobbinsBound, RlError> {
    if !in_unit_interval(p) || !in_unit_interval(best) || best.is_one() {
        return Err(RlError::Interval(
            "Bernoulli means (best must be below one)",
        ));
    }
    if p >= best {
        return Err(RlError::NotSuboptimal);
    }
    let p_law = [p.clone(), Q::one() - p];
    let best_law = [best.clone(), Q::one() - best];
    let Divergence::Finite(divergence) = kl(&p_law, &best_law) else {
        unreachable!("both reference Bernoulli outcomes have positive probability");
    };
    let pulls_per_log_rounds = Expr::pow(divergence, -1).expect("KL of distinct laws is positive");
    Ok(BernoulliLaiRobbinsBound {
        gap: best - p,
        pulls_per_log_rounds,
    })
}

fn validate_pair(p: &[Q], q: &[Q]) -> Result<(), RlError> {
    if p.len() != q.len() {
        return Err(RlError::Shape("common probability alphabet"));
    }
    if !unit_mass(p) || !unit_mass(q) {
        return Err(RlError::Distribution("discrete law"));
    }
    Ok(())
}

fn variation(p: &[Q], q: &[Q]) -> Q {
    p.iter().zip(q).map(|(p, q)| (p - q).abs()).sum::<Q>() / Q::from_integer(2.into())
}

fn kl(p: &[Q], q: &[Q]) -> Divergence {
    let mut terms = Vec::new();
    for (p, q) in p.iter().zip(q) {
        if p.is_zero() || p == q {
            continue;
        }
        if q.is_zero() {
            return Divergence::PositiveInfinity;
        }
        terms.push(Expr::mul([
            Expr::from_normalized_rational(p.clone()),
            ln(Expr::from_normalized_rational(p / q)),
        ]));
    }
    Divergence::Finite(Expr::add(terms))
}
