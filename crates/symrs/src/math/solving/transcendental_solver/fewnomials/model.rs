//! Exact input, like-term collection and interval evaluation of sparse products.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::ball::{Error, RealBall, Result};
use symrs_core::check_cancelled;

/// `coefficient * product_j x_j^powers[j] * exp(sum_j rates[j] * x_j)`.
/// Both exponent vectors follow the coordinate order of the input box.
/// An absent factor has exponent zero, including at a zero coordinate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FewnomialTerm {
    pub coefficient: BigRational,
    pub powers: Vec<BigRational>,
    pub rates: Vec<BigRational>,
}

impl FewnomialTerm {
    /// A term `coefficient * x^power * exp(rate * x)`.
    #[must_use]
    pub fn univariate(coefficient: BigRational, power: BigRational, rate: BigRational) -> Self {
        Self {
            coefficient,
            powers: vec![power],
            rates: vec![rate],
        }
    }

    fn validate_domain(&self, domain: &[RealBall]) -> Result<()> {
        for (x, power) in domain.iter().zip(&self.powers) {
            if !power.is_integer() && !x.is_strictly_positive() {
                return Err(Error::Domain(
                    "fractional powers require positive coordinates",
                ));
            }
            if power.is_negative() && x.contains_zero() {
                return Err(Error::Domain("negative powers require nonzero coordinates"));
            }
        }
        Ok(())
    }

    fn basis(&self, region: &[RealBall]) -> Result<RealBall> {
        let precision = region[0].precision();
        let mut value: Option<RealBall> = None;
        for (x, power) in region.iter().zip(&self.powers) {
            if power.is_zero() {
                continue;
            }
            let factor = real_power(x, power)?;
            value = Some(match value {
                Some(product) => product.mul(&factor),
                None => factor,
            });
        }
        let product = value.unwrap_or_else(|| RealBall::one(precision));
        if self.rates.iter().all(Zero::is_zero) {
            return Ok(product);
        }
        let rates: Vec<_> = self
            .rates
            .iter()
            .map(|b| RealBall::from_rational(b, precision))
            .collect();
        let phase = RealBall::dot(&rates, region, precision)?;
        if phase.is_exact_zero() {
            return Ok(product);
        }
        Ok(product.mul(&phase.exp()?))
    }
}

/// Terms sorted by (rate, power), with distinct support and nonzero coefficients.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct Equation(Vec<FewnomialTerm>);

impl Equation {
    pub(super) fn new(terms: &[FewnomialTerm], domain: &[RealBall]) -> Result<Self> {
        for term in terms {
            check_cancelled()?;
            term.validate_domain(domain)?;
        }
        let mut equation = Self::canonical(terms, domain.len())?;
        let Some(first) = equation.0.first() else {
            return Ok(equation);
        };
        // Removing common zero-free factors also prevents over/underflow from
        // a large exponential offset shared by every term.
        let scale = first.coefficient.clone();
        for (axis, x) in domain.iter().enumerate() {
            let rate = if x.midpoint().is_negative() {
                equation.0.iter().map(|t| &t.rates[axis]).min()
            } else {
                equation.0.iter().map(|t| &t.rates[axis]).max()
            }
            .expect("nonempty support")
            .clone();
            let power = if x.contains_zero() {
                BigRational::zero()
            } else {
                equation
                    .0
                    .iter()
                    .map(|t| &t.powers[axis])
                    .min()
                    .expect("nonempty support")
                    .clone()
            };
            for term in &mut equation.0 {
                check_cancelled()?;
                term.rates[axis] -= &rate;
                term.powers[axis] -= &power;
            }
        }
        for term in &mut equation.0 {
            term.coefficient /= &scale;
        }
        Ok(equation)
    }

    pub(super) fn canonical(terms: &[FewnomialTerm], dimension: usize) -> Result<Self> {
        let mut support = BTreeMap::new();
        for term in terms {
            check_cancelled()?;
            if term.powers.len() != dimension || term.rates.len() != dimension {
                return Err(Error::DimensionMismatch);
            }
            let key = (term.rates.clone(), term.powers.clone());
            *support.entry(key).or_default() += &term.coefficient;
        }
        Ok(Self::collect(support))
    }

    pub(super) fn terms(&self) -> &[FewnomialTerm] {
        &self.0
    }

    pub(super) fn evaluate(&self, region: &[RealBall]) -> Result<RealBall> {
        let precision = region[0].precision();
        let mut coefficients = Vec::with_capacity(self.0.len());
        let mut values = Vec::with_capacity(self.0.len());
        for term in &self.0 {
            check_cancelled()?;
            coefficients.push(RealBall::from_rational(&term.coefficient, precision));
            values.push(term.basis(region)?);
        }
        // One final rounding preserves exact cancellation at rational cuts.
        RealBall::dot(&coefficients, &values, precision)
    }

    pub(super) fn partial(&self, axis: usize) -> Result<Self> {
        let mut support = BTreeMap::new();
        for term in &self.0 {
            check_cancelled()?;
            let power = &term.powers[axis];
            let rate = &term.rates[axis];
            if !power.is_zero() {
                let mut powers = term.powers.clone();
                powers[axis] -= BigRational::one();
                *support.entry((term.rates.clone(), powers)).or_default() +=
                    &term.coefficient * power;
            }
            if !rate.is_zero() {
                let key = (term.rates.clone(), term.powers.clone());
                *support.entry(key).or_default() += &term.coefficient * rate;
            }
        }
        Ok(Self::collect(support))
    }

    fn collect(support: BTreeMap<(Vec<BigRational>, Vec<BigRational>), BigRational>) -> Self {
        Self(
            support
                .into_iter()
                .filter(|(_, c)| !c.is_zero())
                .map(|((rates, powers), coefficient)| FewnomialTerm {
                    coefficient,
                    powers,
                    rates,
                })
                .collect(),
        )
    }
}

fn real_power(x: &RealBall, power: &BigRational) -> Result<RealBall> {
    if power.is_one() {
        return Ok(x.clone());
    }
    if !power.is_integer() {
        return x
            .ln()?
            .mul(&RealBall::from_rational(power, x.precision()))
            .exp();
    }
    if power.is_negative() {
        x.recip()?.checked_pow_biguint(power.numer().magnitude())
    } else {
        x.checked_pow_biguint(power.numer().magnitude())
    }
}
