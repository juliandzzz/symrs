//! One-dimensional frequency generators, boundary-value solutions, and invariant densities.

use num_rational::BigRational;
use num_traits::One;
use symrs::math::{gamma, hypergeometric_pfq, real_power};
use symrs::{Expr, Symbol, exp, ln};
use symrs_sde::{SdeConvention, SdeSystem};

use super::{
    Domain, PopulationError, RequireDomain, complement, exprel, neg, quotient, small_pfq, sub,
};

/// Constant coefficients of the frequency drift `s*x*(1-x) + u*(1-x) - v*x`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FrequencyDrift {
    genic: Expr,
    gain: Expr,
    loss: Expr,
}

/// A diffusion clock with instantaneous variance `c*x*(1-x)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FrequencyDiffusion {
    variance_rate: Expr,
}

impl FrequencyDrift {
    /// Constructs drift from a real genic coefficient and nonnegative mutation coefficients.
    pub fn new(genic: &Expr, gain: &Expr, loss: &Expr) -> Result<Self, PopulationError> {
        Ok(Self {
            genic: Domain::Real.require(genic, "genic coefficient must be real")?,
            gain: Domain::Nonnegative.require(gain, "gain rate must be nonnegative")?,
            loss: Domain::Nonnegative.require(loss, "loss rate must be nonnegative")?,
        })
    }

    /// No directional drift or recurrent mutation.
    pub fn neutral() -> Self {
        Self {
            genic: Expr::integer(0),
            gain: Expr::integer(0),
            loss: Expr::integer(0),
        }
    }
}

impl FrequencyDiffusion {
    /// Uses `c=1/N` per generation, where `N` is the effective gene-copy size.
    pub fn wright_fisher(gene_copies: &Expr) -> Result<Self, PopulationError> {
        Self::with_variance_rate_numerator(1, gene_copies)
    }

    /// Uses `c=2/N` for the continuous-time Moran clock with `N` ordered
    /// birth/death event opportunities per unit time and sampling with replacement.
    pub fn moran(gene_copies: &Expr) -> Result<Self, PopulationError> {
        Self::with_variance_rate_numerator(2, gene_copies)
    }

    /// The clock multiplier `c` in the instantaneous quadratic variation.
    pub fn variance_rate(&self) -> &Expr {
        &self.variance_rate
    }

    /// Builds the Itô SDE. Use its `fokker_planck` and `backward_equation`
    /// methods for the two evolution operators; boundary conditions are not imposed by either.
    pub fn sde(
        &self,
        state: Symbol,
        time: Symbol,
        drift: &FrequencyDrift,
    ) -> Result<SdeSystem, PopulationError> {
        for coefficient in [&self.variance_rate, &drift.genic, &drift.gain, &drift.loss] {
            if coefficient
                .free_symbols_iter()
                .any(|symbol| symbol == &state || symbol == &time)
            {
                return Err(PopulationError::Domain(
                    "diffusion coefficients must be constant in state and time",
                ));
            }
        }
        let x = frequency(&Expr::symbol(state.name()))?;
        let y = complement(x.clone());
        let xy = Expr::mul([x.clone(), y.clone()]);
        let drift_coefficient = Expr::add([
            Expr::mul([drift.genic.clone(), xy.clone()]),
            Expr::mul([drift.gain.clone(), y]),
            neg(Expr::mul([drift.loss.clone(), x])),
        ]);
        let variance = Expr::mul([self.variance_rate.clone(), xy]);
        let noise = Expr::pow_rational(variance, BigRational::new(1.into(), 2.into()))?;
        Ok(SdeSystem::scalar(
            state,
            time,
            SdeConvention::Ito,
            drift_coefficient,
            noise,
        )?)
    }

    /// Kimura probability of reaching 1 before 0, with real genic coefficient `s`
    /// and no recurrent mutation. The entire `1F1(1;2;z)` avoids an artificial pole at `s=0`.
    pub fn fixation_probability(&self, x: &Expr, genic: &Expr) -> Result<Expr, PopulationError> {
        fixation(&frequency(x)?, &self.scaled_genic(genic)?)
    }

    /// Mean time to reach either absorbing endpoint, with genic drift and no mutation.
    /// Supports real `s`, including the neutral limit; starting at either endpoint gives zero.
    /// A symbolic `x` carries the open-interval guard of the interior expression.
    pub fn mean_absorption_time(&self, x: &Expr, genic: &Expr) -> Result<Expr, PopulationError> {
        let x = frequency(x)?;
        let q = self.scaled_genic(genic)?;
        let y = complement(x.clone());
        let scale = self.absorption_time_scale()?;
        if x.is_zero() || y.is_zero() {
            return Ok(Expr::mul([Expr::integer(0), x, q, scale]));
        }
        let x = interior(&x)?;
        let y = complement(x.clone());
        if q.is_zero() {
            return Ok(Expr::mul([
                neg(scale),
                Expr::add([
                    Expr::mul([x.clone(), ln(&x)]),
                    Expr::mul([y.clone(), ln(&y)]),
                ]),
            ])
            .with_conditions(q.domain_conditions().iter().cloned()));
        }
        let probability = fixation(&x, &q)?;
        Ok(Expr::mul([
            scale,
            Expr::add([
                Expr::mul([complement(probability.clone()), green_left(&x, &q)?]),
                Expr::mul([probability, green_left(&y, &neg(q))?]),
            ]),
        ]))
    }

    /// Mean absorption time conditional on reaching 1, with genic drift and no mutation.
    /// Undefined at x=0, zero at x=1, and guarded to the open interval for symbolic x.
    pub fn conditional_time_to_fixation(
        &self,
        x: &Expr,
        genic: &Expr,
    ) -> Result<Expr, PopulationError> {
        self.conditional_time(
            frequency(x)?,
            self.scaled_genic(genic)?,
            "conditioning on fixation requires x > 0",
        )
    }

    /// Mean absorption time conditional on reaching 0, with genic drift and no mutation.
    /// Undefined at x=1, zero at x=0, and guarded to the open interval for symbolic x.
    pub fn conditional_time_to_loss(
        &self,
        x: &Expr,
        genic: &Expr,
    ) -> Result<Expr, PopulationError> {
        self.conditional_time(
            complement(frequency(x)?),
            neg(self.scaled_genic(genic)?),
            "conditioning on loss requires x < 1",
        )
    }

    /// The neutral case of [`Self::conditional_time_to_fixation`].
    pub fn neutral_time_to_fixation(&self, x: &Expr) -> Result<Expr, PopulationError> {
        self.conditional_time_to_fixation(x, &Expr::integer(0))
    }

    /// The neutral case of [`Self::conditional_time_to_loss`].
    pub fn neutral_time_to_loss(&self, x: &Expr) -> Result<Expr, PopulationError> {
        self.conditional_time_to_loss(x, &Expr::integer(0))
    }

    /// Normalized zero-flux density on `0 < x < 1` for strictly positive two-way
    /// mutation. Its normalizer is `B(a,b) * 1F1(a; a+b; q)` where
    /// `a=2u/c`, `b=2v/c`, and `q=2s/c`. The neutral case is Beta(a,b).
    pub fn stationary_density(
        &self,
        x: &Expr,
        drift: &FrequencyDrift,
    ) -> Result<Expr, PopulationError> {
        let x = interior(x)?;
        let alpha = self.scaled(
            &Domain::Positive.require(&drift.gain, "stationary density requires positive gain")?,
        )?;
        let beta = self.scaled(
            &Domain::Positive.require(&drift.loss, "stationary density requires positive loss")?,
        )?;
        let q = self.scaled(&drift.genic)?;
        let sum = Expr::add([alpha.clone(), beta.clone()]);
        let beta_normalizer = quotient(Expr::mul([gamma(&alpha)?, gamma(&beta)?]), gamma(&sum)?)?;
        let tilting = if q.is_zero() {
            Expr::integer(1).with_conditions(q.domain_conditions().iter().cloned())
        } else {
            quotient(
                exp(Expr::mul([q.clone(), x.clone()])),
                hypergeometric_pfq(std::slice::from_ref(&alpha), &[sum], q)?,
            )?
        };
        let left = positive_power(x.clone(), sub(alpha, Expr::integer(1)))?;
        let right = positive_power(complement(x.clone()), sub(beta, Expr::integer(1)))?;
        quotient(
            Expr::mul([left, right, tilting])
                .with_conditions(x.domain_conditions().iter().cloned()),
            beta_normalizer,
        )
    }

    fn conditional_time(
        &self,
        x: Expr,
        q: Expr,
        message: &'static str,
    ) -> Result<Expr, PopulationError> {
        let x = Domain::Positive.require(&x, message)?;
        let y = complement(x.clone());
        let scale = self.absorption_time_scale()?;
        if y.is_zero() {
            return Ok(Expr::mul([y, scale, q]));
        }
        let x = interior(&x)?;
        let y = complement(x.clone());
        if q.is_zero() {
            return quotient(Expr::mul([neg(scale), y.clone(), ln(&y)]), x)
                .map(|mean| mean.with_conditions(q.domain_conditions().iter().cloned()));
        }
        // Green occupation weighted by the probability of hitting 1, then divided
        // by the initial hitting probability. The divided difference removes the q=0 pole.
        let u = fixation(&x, &q)?;
        let odds_against = quotient(complement(u.clone()), u)?;
        let correction = sub(
            Expr::mul([odds_against, green_odd_difference(&x, &q)?]),
            green_odd_difference(&y, &q)?,
        );
        let correction = quotient(correction, exprel(neg(q.clone()))?)?;
        Ok(Expr::mul([
            scale,
            Expr::add([green_left(&y, &q)?, correction]),
        ]))
    }

    fn with_variance_rate_numerator(
        numerator: u8,
        population: &Expr,
    ) -> Result<Self, PopulationError> {
        let size =
            Domain::Positive.require(population, "gene-copy size must be strictly positive")?;
        Ok(Self {
            variance_rate: quotient(Expr::integer(numerator), size)?,
        })
    }

    fn scaled_genic(&self, genic: &Expr) -> Result<Expr, PopulationError> {
        self.scaled(&Domain::Real.require(genic, "genic coefficient must be real")?)
    }

    fn scaled(&self, coefficient: &Expr) -> Result<Expr, PopulationError> {
        Ok(Expr::mul([
            self.absorption_time_scale()?,
            coefficient.clone(),
        ]))
    }

    fn absorption_time_scale(&self) -> Result<Expr, PopulationError> {
        quotient(Expr::integer(2), self.variance_rate.clone())
    }
}

fn frequency(x: &Expr) -> Result<Expr, PopulationError> {
    Domain::Frequency.require(x, "frequency must be in [0, 1]")
}

fn interior(x: &Expr) -> Result<Expr, PopulationError> {
    Domain::InteriorFrequency.require(x, "frequency must be in (0, 1)")
}

fn fixation(x: &Expr, q: &Expr) -> Result<Expr, PopulationError> {
    if q.is_zero() || x.is_zero() || x.as_rational().is_some_and(One::is_one) {
        return Ok(x.with_conditions(q.domain_conditions().iter().cloned()));
    }
    let q = neg(q.clone());
    quotient(
        Expr::mul([x.clone(), exprel(Expr::mul([q.clone(), x.clone()]))?]),
        exprel(q)?,
    )
}

fn green_left(x: &Expr, q: &Expr) -> Result<Expr, PopulationError> {
    // Integral from 0 to x of (exp(q*u)-1)/(q*u*(1-u)).
    let y = complement(x.clone());
    let a = small_pfq(&[1, 1], &[2, 2], Expr::mul([q.clone(), x.clone()]))?;
    let b = small_pfq(&[1, 1], &[2, 2], neg(Expr::mul([q.clone(), y.clone()])))?;
    let c = small_pfq(&[1, 1], &[2, 2], neg(q.clone()))?;
    Ok(Expr::add([
        Expr::mul([x.clone(), a]),
        Expr::mul([exp(q), sub(Expr::mul([y.clone(), b]), c)]),
        neg(Expr::mul([exprel(q.clone())?, ln(y)])),
    ]))
}

fn green_odd_difference(x: &Expr, q: &Expr) -> Result<Expr, PopulationError> {
    Ok(Expr::add([
        green_divided_difference(x, q)?,
        green_divided_difference(x, &neg(q.clone()))?,
    ]))
}

// (G(x,q) - G(x,0))/q with its removable singularity filled in.
fn green_divided_difference(x: &Expr, q: &Expr) -> Result<Expr, PopulationError> {
    let y = complement(x.clone());
    let h = |z| -> Result<Expr, PopulationError> {
        Ok(Expr::rational(1, 4)? * small_pfq(&[1, 2], &[3, 3], z)?)
    };
    let a = x * x * h(q * x)?;
    let b = &y * &y * h(-q * &y)?;
    let c = h(-q)?;
    let log_factor = Expr::rational(1, 2)? * small_pfq(&[1], &[3], q.clone())?;
    Ok(a + exp(q) * (c - b) - x * exprel(q.clone())? - log_factor * ln(y))
}

fn positive_power(base: Expr, exponent: Expr) -> Result<Expr, PopulationError> {
    if let Some(power) = exponent.as_rational() {
        if exponent.is_zero() {
            return Ok(
                Expr::integer(1).with_conditions(exponent.domain_conditions().iter().cloned())
            );
        }
        return Ok(Expr::pow_rational(base, power.clone())?
            .with_conditions(exponent.domain_conditions().iter().cloned()));
    }
    Ok(real_power(base, exponent))
}
