//! Equilibrium partition functions and local cooperativity from occupancy fluctuations.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::Expr;
use symrs_algebra::UniPolynomial;

use crate::ScalarDomain::{Nonnegative, Positive};

use super::{AllosteryError, AllosteryLimits, Result, require, restrict_expr};

/// A positive-coefficient binding polynomial `Z(x)` for a fixed number of sites.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BindingPolynomial {
    partition: UniPolynomial,
    sites: usize,
}

/// Exact occupancy and fluctuation identities evaluated at a particular concentration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BindingCertificate {
    pub concentration: BigRational,
    pub partition: BigRational,
    pub mean_bound: BigRational,
    pub variance_bound: BigRational,
    pub fractional_occupancy: BigRational,
    /// Undefined at zero concentration, where the log occupancy odds are undefined.
    pub hill: Option<HillCertificate>,
}

/// Local Hill slope, not a Hill fit or a global assertion of cooperativity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HillCertificate {
    /// `d log(θ / (1 − θ)) / d log(x)` at the sampled concentration.
    pub slope: BigRational,
    /// Above/equal/below unit slope is positive/neutral/negative cooperativity here.
    pub versus_independent: Ordering,
}

impl BindingPolynomial {
    /// Concerted two-state MWC partition `(1+x/K_R)^n + L(1+x/K_T)^n`.
    /// `L` is the unliganded T:R weight ratio; `L = 0` removes the T state.
    ///
    /// # Errors
    /// Rejects a zero or excessive site count, nonpositive dissociation constants,
    /// or a negative unliganded ratio.
    pub fn mwc(
        sites: usize,
        relaxed_kd: &BigRational,
        tense_kd: &BigRational,
        unliganded_ratio: &BigRational,
        limits: AllosteryLimits,
    ) -> Result<Self> {
        limits.check_degree(sites)?;
        require(relaxed_kd, "relaxed-state dissociation constant", Positive)?;
        require(tense_kd, "tense-state dissociation constant", Positive)?;
        require(unliganded_ratio, "unliganded T:R ratio", Nonnegative)?;
        let mut relaxed = BigRational::one();
        let mut tense = unliganded_ratio.clone();
        let weights = (0..=sites).map(|bound| {
            let weight = &relaxed + &tense;
            if bound < sites {
                relaxed /= relaxed_kd;
                tense /= tense_kd;
            }
            weight
        });
        Ok(Self::with_degeneracies(sites, weights))
    }

    /// Sequential KNF partition for sites equivalent at a fixed occupancy.
    /// `step_kd[j-1]` is the microscopic dissociation constant for binding the
    /// `j`th ligand to a remaining equivalent site. The coefficient of `x^j`
    /// is `C(n,j) / ∏_{i=1}^j K_i`; macroscopic step constants already include
    /// degeneracy and are not inputs to this model.
    ///
    /// # Errors
    /// Rejects an empty or excessive site count or a nonpositive step constant.
    pub fn knf(step_kd: &[BigRational], limits: AllosteryLimits) -> Result<Self> {
        let sites = step_kd.len();
        limits.check_degree(sites)?;
        for kd in step_kd {
            require(kd, "step dissociation constant", Positive)?;
        }
        let one = BigRational::one();
        let subsequent = step_kd.iter().scan(one.clone(), |weight, kd| {
            *weight /= kd;
            Some(weight.clone())
        });
        Ok(Self::with_degeneracies(
            sites,
            std::iter::once(one).chain(subsequent),
        ))
    }

    /// Number of binding sites.
    pub const fn sites(&self) -> usize {
        self.sites
    }

    /// Exact polynomial in ascending degree order through the algebra backbone.
    pub fn partition(&self) -> &UniPolynomial {
        &self.partition
    }

    /// Occupancy `x Z'(x) / (n Z(x))`, with a real nonnegative guard on symbolic `x`.
    ///
    /// # Errors
    /// Rejects a known out-of-domain concentration or failed expression construction.
    pub fn occupancy_expr(&self, concentration: &Expr) -> Result<Expr> {
        let x = restrict_expr(concentration, "ligand concentration", Nonnegative)?;
        let denominator = evaluate_expr(&self.partition, &x);
        let numerator = evaluate_expr(&self.occupancy_numerator(), &x);
        Ok(numerator * Expr::pow(denominator, -1)?)
    }

    /// Exact local Hill slope in the log occupancy odds, guarded by `x > 0`.
    /// If `M₁ = x Z'(x)` and `M₂ = x M₁'(x)`, this is
    /// `n (M₂ Z − M₁²) / (M₁ (n Z − M₁))`. On the domain, `0 < M₁ < n Z`.
    ///
    /// # Errors
    /// Rejects a known nonpositive or nonreal concentration, or failed expression construction.
    pub fn hill_expr(&self, concentration: &Expr) -> Result<Expr> {
        let x = restrict_expr(concentration, "ligand concentration", Positive)?;
        let first = euler_derivative(&self.partition);
        let second = euler_derivative(&first);
        let z = evaluate_expr(&self.partition, &x);
        let m1 = evaluate_expr(&first, &x);
        let m2 = evaluate_expr(&second, &x);
        let sites = Expr::integer(self.sites);
        let numerator = &sites * (m2 * &z - &m1 * &m1);
        let denominator = &m1 * (sites * z - &m1);
        Ok(numerator * Expr::pow(denominator, -1)?)
    }

    /// Exact occupancy, variance and local Hill slope at a nonnegative rational concentration.
    /// At positive concentration the variance is strictly positive, so occupancy
    /// is strictly increasing with log concentration.
    ///
    /// # Errors
    /// Rejects negative concentration.
    pub fn certify(&self, concentration: &BigRational) -> Result<BindingCertificate> {
        require(concentration, "ligand concentration", Nonnegative)?;
        let partition = self.partition.evaluate(concentration);
        let first = euler_derivative(&self.partition);
        let second = euler_derivative(&first);
        let mean_bound = first.evaluate(concentration) / &partition;
        let second_moment = second.evaluate(concentration) / &partition;
        let variance_bound = second_moment - &mean_bound * &mean_bound;
        let sites = BigRational::from_integer(self.sites.into());
        let fractional_occupancy = &mean_bound / &sites;
        let hill = (!concentration.is_zero()).then(|| {
            let independent_variance = &mean_bound * (BigRational::one() - &fractional_occupancy);
            HillCertificate {
                slope: &variance_bound / &independent_variance,
                versus_independent: variance_bound.cmp(&independent_variance),
            }
        });
        Ok(BindingCertificate {
            concentration: concentration.clone(),
            partition,
            mean_bound,
            variance_bound,
            fractional_occupancy,
            hill,
        })
    }

    pub(super) fn occupancy_numerator(&self) -> UniPolynomial {
        let inverse_sites = BigRational::new(1.into(), self.sites.into());
        euler_derivative(&self.partition).scale(&inverse_sites)
    }

    fn with_degeneracies(sites: usize, weights: impl Iterator<Item = BigRational>) -> Self {
        let mut choose = BigInt::one();
        let partition = weights
            .enumerate()
            .map(|(bound, weight)| {
                let coefficient = weight * &choose;
                choose = choose.clone() * (sites - bound) / (bound + 1);
                coefficient
            })
            .collect();
        Self { partition, sites }
    }
}

impl BindingCertificate {
    /// Recomputes the exact identities from the declared model and concentration.
    ///
    /// # Errors
    /// Rejects out-of-domain concentration or evidence inconsistent with the model.
    pub fn verify(&self, model: &BindingPolynomial) -> Result<()> {
        if model.certify(&self.concentration)? != *self {
            return Err(AllosteryError::InvalidCertificate(
                "occupancy and Hill slope",
            ));
        }
        Ok(())
    }
}

fn euler_derivative(polynomial: &UniPolynomial) -> UniPolynomial {
    polynomial.derivative() * UniPolynomial::monomial(1, BigRational::one())
}

fn evaluate_expr(polynomial: &UniPolynomial, x: &Expr) -> Expr {
    polynomial
        .coefficients()
        .iter()
        .rev()
        .fold(Expr::integer(0), |value, coefficient| {
            value * x + Expr::from_normalized_rational(coefficient.clone())
        })
}
