//! Exact stationary law of a two-state switching immigration–death process.
//!
//! State 0 switches to state 1 at rate `p`; state 1 switches back at rate `q`.
//! Immigration increases the count by one at rate `lambda` only in state 1.
//! Each individual leaves at rate `delta` in either state. The rate domain is
//! real `p, q, delta > 0` and `lambda >= 0` (including a point mass at zero
//! when `lambda = 0`). Write `a = p/delta`, `b = q/delta`, and
//! `r = lambda/delta`. The stationary count is Poisson conditional on its
//! intensity `L = r X`, with `X ~ Beta(a,b)`.
//!
//! With `M(a;c;x) = 1F1(a;c;x)` in the power-series convention, the PGF is
//! `M(a;a+b;r(z-1))`, not `M(a;a+b;r(1-z))`. The order-`n` derivative
//! shifts both parameters by `+n`; setting `z = 0` gives the PMF with
//! argument `-r` and the factorial-moment prefactor divided by `n!`.
//! SymRS represents general `M` values as unevaluated `HypergeometricPFQ` heads.
//!
//! If `F_k` is the count factorial moment and `A_k` restricts it to state 1,
//! stationarity gives `delta F_(k+1) = lambda A_k` and
//! `(p+q+k delta) A_k = (p+k delta) F_k`, with `F_0 = 1`. These equations
//! give the coefficients in the PGF series about `z = 1`.

use num_bigint::BigInt;
use symrs::math::{HypergeometricError, hypergeometric_pfq};
use symrs::{DomainCondition, Expr};
use symrs_stats::{Distribution, ProbabilityError};
use thiserror::Error;

use crate::ScalarDomain;

/// A stationary telegraph count law with exact rates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Telegraph {
    active_shape: Expr,
    shape_sum: Expr,
    mixing_variance: Expr,
    scale: Expr,
    rate_conditions: Vec<DomainCondition>,
}

/// The two contributions to total variance under the conditional Poisson law.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VarianceSplit {
    mean_conditional_variance: Expr,
    variance_conditional_mean: Expr,
}

/// Errors in constructing or representing a stationary telegraph law.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum TelegraphError {
    /// The named rate is exactly known to be outside its required real domain.
    #[error("{0} is outside the stationary telegraph rate domain")]
    InvalidRate(&'static str),
    /// The hypergeometric expression could not be represented by SymRS.
    #[error(transparent)]
    Hypergeometric(#[from] HypergeometricError),
    /// The stationary beta mixing law could not be constructed.
    #[error(transparent)]
    MixingLaw(#[from] ProbabilityError),
    /// Variance divided by the mean is undefined for the zero-count law.
    #[error("Fano factor is undefined when the stationary mean is zero")]
    ZeroMean,
}

impl Telegraph {
    /// Constructs the law from switch-on `p`, switch-off `q`, immigration
    /// `lambda`, and per-individual removal `delta`, in that order.
    ///
    /// Symbolic rates carry real positivity (`p`, `q`, `delta`) or real
    /// nonnegativity (`lambda`) assumptions on every returned expression.
    ///
    /// # Errors
    /// Returns [`TelegraphError::InvalidRate`] for an out-of-domain rational
    /// rate or an exactly nonreal Gaussian rational rate.
    /// Also rejects exactly invalid normalized beta shapes, including a
    /// symbolic rate combination whose sum cancels to zero.
    pub fn new(p: Expr, q: Expr, lambda: Expr, delta: Expr) -> Result<Self, TelegraphError> {
        let p = ScalarDomain::Positive
            .restrict(&p)
            .ok_or(TelegraphError::InvalidRate("p"))?;
        let q = ScalarDomain::Positive
            .restrict(&q)
            .ok_or(TelegraphError::InvalidRate("q"))?;
        let lambda = ScalarDomain::Nonnegative
            .restrict(&lambda)
            .ok_or(TelegraphError::InvalidRate("lambda"))?;
        let delta = ScalarDomain::Positive
            .restrict(&delta)
            .ok_or(TelegraphError::InvalidRate("delta"))?;
        let rate_conditions = [&p, &q, &lambda, &delta]
            .into_iter()
            .flat_map(|rate| rate.domain_conditions().iter().cloned())
            .collect();
        let inv_delta = positive_reciprocal(delta);
        let active_shape = Expr::mul([p, inv_delta.clone()]);
        let inactive_shape = Expr::mul([q, inv_delta.clone()]);
        let shape_sum = ScalarDomain::Positive
            .restrict(&Expr::add([active_shape.clone(), inactive_shape.clone()]))
            .ok_or(TelegraphError::InvalidRate("scaled switching-rate sum"))?;
        let mixing_variance =
            Distribution::beta(active_shape.clone(), inactive_shape)?.variance()?;
        Ok(Self {
            active_shape,
            shape_sum,
            mixing_variance,
            scale: Expr::mul([lambda, inv_delta]),
            rate_conditions,
        })
    }

    /// Returns `E[z^N]`, exactly one at `z = 1`.
    ///
    /// # Errors
    /// Returns a hypergeometric error if the CAS expression exceeds its resource limits.
    pub fn pgf(&self, z: &Expr) -> Result<Expr, TelegraphError> {
        let displacement = Expr::add([z.clone(), Expr::integer(-1)]);
        let argument = Expr::mul([self.scale.clone(), displacement]);
        self.shifted_kummer(0, argument)
    }

    /// Returns the stationary probability at the nonnegative integer `count`.
    /// This performs finite exact arithmetic with no fixed count limit;
    /// resource use grows with `count`.
    ///
    /// # Errors
    /// Returns a hypergeometric error if the CAS expression exceeds its resource limits.
    pub fn pmf(&self, count: usize) -> Result<Expr, TelegraphError> {
        if self.scale.is_zero() {
            return Ok(self.with_rate_domain(Expr::integer(u8::from(count == 0))));
        }
        let argument = Expr::mul([Expr::integer(-1), self.scale.clone()]);
        let kummer = self.shifted_kummer(count, argument)?;
        let weight = self.factorial_moment(count);
        let factorial: BigInt = (1..=count).map(BigInt::from).product();
        let inverse_factorial = positive_reciprocal(Expr::integer(factorial));
        Ok(Expr::mul([weight, inverse_factorial, kummer]))
    }

    /// Returns the falling factorial moment `E[N(N-1)...(N-order+1)]`.
    /// Order zero returns one, including for a count identically zero.
    /// This performs `order` exact recurrence steps for nonzero immigration.
    pub fn factorial_moment(&self, order: usize) -> Expr {
        let value = if self.scale.is_zero() {
            Expr::integer(u8::from(order == 0))
        } else {
            self.factorial_moments(order)
                .last()
                .expect("the sequence includes the order-zero moment")
        };
        self.with_rate_domain(value)
    }

    /// Returns `E[N^order]` via exact Stirling numbers of the second kind.
    /// Order zero returns one; the coefficient recurrence takes quadratic
    /// time and linear auxiliary storage in `order`.
    ///
    /// # Panics
    /// Panics if the exact coefficient vector cannot fit within the platform’s
    /// maximum vector capacity.
    pub fn raw_moment(&self, order: usize) -> Expr {
        if self.scale.is_zero() {
            return self.with_rate_domain(Expr::integer(u8::from(order == 0)));
        }
        let coefficients = stirling_row(order);
        self.with_rate_domain(Expr::add(
            self.factorial_moments(order)
                .zip(coefficients)
                .map(|(moment, coefficient)| Expr::mul([moment, Expr::integer(coefficient)])),
        ))
    }

    /// Splits `Var(N)` into `E[Var(N|L)] = E[L]` and `Var(E[N|L]) = Var(L)`.
    pub fn variance_split(&self) -> VarianceSplit {
        let variance_conditional_mean = Expr::mul([
            self.scale.clone(),
            self.scale.clone(),
            self.mixing_variance.clone(),
        ]);
        VarianceSplit {
            mean_conditional_variance: self.factorial_moment(1),
            variance_conditional_mean: self.with_rate_domain(variance_conditional_mean),
        }
    }

    /// Returns `Var(N) / E[N]`. With positive immigration this equals
    /// `1 + r b / ((a+b)(a+b+1))`. A symbolic mean carries a nonzero guard.
    ///
    /// # Errors
    /// Returns [`TelegraphError::ZeroMean`] when the count has zero mean.
    pub fn fano_factor(&self) -> Result<Expr, TelegraphError> {
        let split = self.variance_split();
        if split.mean_conditional_variance.is_zero() {
            return Err(TelegraphError::ZeroMean);
        }
        let excess = Expr::mul([
            split.variance_conditional_mean,
            positive_reciprocal(split.mean_conditional_variance),
        ]);
        Ok(Expr::add([Expr::integer(1), excess]))
    }

    fn shifted_kummer(&self, shift: usize, argument: Expr) -> Result<Expr, TelegraphError> {
        let value = if argument.is_zero() {
            Expr::integer(1).with_conditions(argument.domain_conditions().iter().cloned())
        } else {
            let shift = Expr::integer(shift);
            hypergeometric_pfq(
                &[Expr::add([self.active_shape.clone(), shift.clone()])],
                &[Expr::add([self.shape_sum.clone(), shift])],
                argument,
            )?
        };
        Ok(self.with_rate_domain(value))
    }

    fn factorial_moments(&self, order: usize) -> impl Iterator<Item = Expr> + '_ {
        let shape_sum = self.shape_sum.clone();
        let mut moment = Expr::integer(1);
        std::iter::once(moment.clone()).chain((0..order).map(move |j| {
            let offset = Expr::integer(j);
            moment = Expr::mul([
                moment.clone(),
                self.scale.clone(),
                Expr::add([self.active_shape.clone(), offset.clone()]),
                positive_reciprocal(Expr::add([shape_sum.clone(), offset])),
            ]);
            moment.clone()
        }))
    }

    fn with_rate_domain(&self, value: Expr) -> Expr {
        value.with_conditions(self.rate_conditions.iter().cloned())
    }
}

impl VarianceSplit {
    /// Mean conditional variance, `E[Var(N|L)]`.
    pub fn mean_conditional_variance(&self) -> &Expr {
        &self.mean_conditional_variance
    }

    /// Variance of the conditional mean, `Var(E[N|L])`.
    pub fn variance_conditional_mean(&self) -> &Expr {
        &self.variance_conditional_mean
    }

    /// Total stationary variance, the sum of the two contributions.
    pub fn total(&self) -> Expr {
        Expr::add([
            self.mean_conditional_variance.clone(),
            self.variance_conditional_mean.clone(),
        ])
    }
}

fn positive_reciprocal(value: Expr) -> Expr {
    Expr::pow(value, -1).expect("validated stationary parameters give positive denominators")
}

fn stirling_row(order: usize) -> Vec<BigInt> {
    let mut row = vec![BigInt::from(1)];
    for n in 1..=order {
        row.push(BigInt::from(1));
        for j in (1..n).rev() {
            row[j] = &row[j] * j + &row[j - 1];
        }
        row[0] = BigInt::from(0);
    }
    row
}

#[cfg(test)]
mod tests;
