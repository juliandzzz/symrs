//! Exact backward-time clocks for variable-size Kingman coalescents.

use std::num::NonZeroU32;

use symrs::{Expr, MAX_PIECEWISE_BRANCHES, Piecewise, Predicate, exp};

use super::{Domain, PopulationError, RequireDomain, exprel, neg, quotient, sub};

/// One finite backward-time epoch, with a constant positive gene-copy size.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Epoch {
    duration: Expr,
    inverse_size: Expr,
}

/// Consecutive finite epochs followed by one infinite constant-size tail.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PiecewiseDemography {
    epochs: Vec<Epoch>,
    inverse_tail_size: Expr,
}

/// Backward-time size `N(t) = N₀*exp(g*t)`, where `t=0` is the present.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExponentialDemography {
    inverse_initial_size: Expr,
    growth: Expr,
}

impl Epoch {
    /// Both duration and size must be strictly positive.
    pub fn new(duration: &Expr, gene_copies: &Expr) -> Result<Self, PopulationError> {
        Ok(Self {
            duration: Domain::Positive
                .require(duration, "epoch duration must be strictly positive")?,
            inverse_size: inverse_size(gene_copies)?,
        })
    }
}

impl PiecewiseDemography {
    /// The first epoch starts at the present. An empty list is a constant-size clock.
    pub fn new(epochs: Vec<Epoch>, tail_gene_copies: &Expr) -> Result<Self, PopulationError> {
        if epochs.len() > MAX_PIECEWISE_BRANCHES {
            return Err(PopulationError::Domain(
                "too many finite epochs for a Piecewise expression",
            ));
        }
        Ok(Self {
            epochs,
            inverse_tail_size: inverse_size(tail_gene_copies)?,
        })
    }

    /// Returns (instantaneous hazard, cumulative hazard from the present) with fixed
    /// lineage count `k`, at backward time `t >= 0`. The hazard is right-continuous
    /// and has value `binomial(k,2)/N(t)`; its integral is continuous.
    pub fn hazards(
        &self,
        lineages: NonZeroU32,
        time: &Expr,
    ) -> Result<(Piecewise, Piecewise), PopulationError> {
        let time = backward_time(time)?;
        let pairs = pair_count(lineages);
        let conditions = time.domain_conditions();
        let mut start = Expr::integer(0);
        let mut cumulative = Expr::integer(0);
        let mut rates = Vec::with_capacity(self.epochs.len());
        let mut integrals = Vec::with_capacity(self.epochs.len());
        for epoch in &self.epochs {
            let end = Expr::add([start.clone(), epoch.duration.clone()]);
            let branch = Predicate::negative(sub(time.clone(), end.clone()));
            let rate = Expr::mul([pairs.clone(), epoch.inverse_size.clone()]);
            let value = cumulative_at(&cumulative, &rate, &time, &start);
            rates.push((
                rate.with_conditions(conditions.iter().cloned()),
                branch.clone(),
            ));
            integrals.push((value, branch));
            cumulative += rate * &epoch.duration;
            start = end;
        }
        let rate = Expr::mul([pairs, self.inverse_tail_size.clone()])
            .with_conditions(conditions.iter().cloned());
        let value = cumulative_at(&cumulative, &rate, &time, &start);
        Ok((
            Piecewise::new(rates, Some(rate))?,
            Piecewise::new(integrals, Some(value))?,
        ))
    }
}

impl ExponentialDemography {
    /// The growth coefficient is signed in backward time. Zero gives constant size.
    pub fn new(
        present_gene_copies: &Expr,
        backward_growth: &Expr,
    ) -> Result<Self, PopulationError> {
        Ok(Self {
            inverse_initial_size: inverse_size(present_gene_copies)?,
            growth: Domain::Real.require(backward_growth, "growth coefficient must be real")?,
        })
    }

    /// Returns `(binomial(k,2)/N(t), ∫₀ᵗ binomial(k,2)/N(u) du)`.
    /// Lineage count stays fixed within the waiting interval; `t` is measured backward.
    pub fn hazards(
        &self,
        lineages: NonZeroU32,
        time: &Expr,
    ) -> Result<(Expr, Expr), PopulationError> {
        let time = backward_time(time)?;
        let rate = Expr::mul([pair_count(lineages), self.inverse_initial_size.clone()]);
        let z = neg(Expr::mul([self.growth.clone(), time.clone()]));
        let factor = if z.is_zero() {
            Expr::integer(1).with_conditions(z.domain_conditions().iter().cloned())
        } else {
            exp(&z)
        };
        Ok((
            Expr::mul([rate.clone(), factor]),
            Expr::mul([rate, time, exprel(z)?]),
        ))
    }
}

fn backward_time(time: &Expr) -> Result<Expr, PopulationError> {
    Domain::Nonnegative.require(time, "backward time must be nonnegative")
}

fn inverse_size(size: &Expr) -> Result<Expr, PopulationError> {
    quotient(
        Expr::integer(1),
        Domain::Positive.require(size, "gene-copy size must be positive")?,
    )
}

fn pair_count(lineages: NonZeroU32) -> Expr {
    let k = u64::from(lineages.get());
    Expr::integer(k * (k - 1) / 2)
}

fn cumulative_at(accumulated: &Expr, rate: &Expr, time: &Expr, start: &Expr) -> Expr {
    Expr::add([
        accumulated.clone(),
        Expr::mul([rate.clone(), sub(time.clone(), start.clone())]),
    ])
}
