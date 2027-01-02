//! Binary Bliss independence and exact Loewe dose additivity.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::math::{RealAlgebraic, RealAlgebraicLimits};

use crate::ScalarDomain::{Frequency, Nonnegative, Positive};

use super::{
    AllosteryError, AllosteryLimits, DoseInversionCertificate, DoseResponse, Result, require,
};

/// Exact Bliss expectation and the signed observed-minus-expected contrast.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlissCertificate {
    pub monotherapy_effects: [BigRational; 2],
    pub observed: BigRational,
    pub expected: BigRational,
    pub excess: BigRational,
}

/// At a fixed positive effect, the first-quadrant additive line segment
/// `d₁/D₁ + d₂/D₂ = 1`, where `Dᵢ` are the monotherapy inverse doses.
#[derive(Clone, Debug)]
pub struct LoeweIsobole {
    inversions: [DoseInversionCertificate; 2],
}

/// Exact combination index for a pair of doses at the isobole's effect.
#[derive(Clone, Debug)]
pub struct LoeweCertificate {
    pub doses: [BigRational; 2],
    pub combination_index: RealAlgebraic,
    /// Below/equal/above the dose-additivity isobole, i.e. CI compared with one.
    pub versus_additivity: Ordering,
}

/// For fractional effects at matched conditions, Bliss assumes independent
/// non-response and predicts `1 − (1 − e₁)(1 − e₂)`.
///
/// # Errors
/// Rejects monotherapy effects outside `[0,1]`.
pub fn bliss_independence(effects: [&BigRational; 2]) -> Result<BigRational> {
    let [first, second] = effects;
    require(first, "first monotherapy effect", Frequency)?;
    require(second, "second monotherapy effect", Frequency)?;
    Ok(first + second - first * second)
}

impl BlissCertificate {
    /// Computes the exact Bliss expectation and the observed-minus-expected contrast.
    ///
    /// # Errors
    /// Rejects monotherapy or observed effects outside `[0,1]`.
    pub fn new(effects: [&BigRational; 2], observed: &BigRational) -> Result<Self> {
        require(observed, "observed combination effect", Frequency)?;
        let expected = bliss_independence(effects)?;
        let [first, second] = effects;
        Ok(Self {
            monotherapy_effects: [first.clone(), second.clone()],
            observed: observed.clone(),
            excess: observed - &expected,
            expected,
        })
    }

    /// Rechecks the exact Bliss expectation and signed contrast.
    ///
    /// # Errors
    /// Rejects out-of-domain effects or inconsistent evidence.
    pub fn verify(&self) -> Result<()> {
        let [first, second] = &self.monotherapy_effects;
        if Self::new([first, second], &self.observed)? != *self {
            return Err(AllosteryError::InvalidCertificate(
                "Bliss expectation and contrast",
            ));
        }
        Ok(())
    }
}

impl LoeweIsobole {
    /// Constructs the additive isobole at an effect both agents can attain.
    ///
    /// # Errors
    /// Requires `0 < effect < min(emax₁, emax₂)` and exact isolation within the budgets.
    pub fn new(
        models: [&DoseResponse; 2],
        effect: &BigRational,
        limits: AllosteryLimits,
    ) -> Result<Self> {
        require(effect, "Loewe target effect", Positive)?;
        let [first, second] = models;
        Ok(Self {
            inversions: [
                first.invert(effect, limits)?,
                second.invert(effect, limits)?,
            ],
        })
    }

    /// The common fractional effect at which dose additivity is evaluated.
    pub fn effect(&self) -> &BigRational {
        self.inversions[0].effect()
    }

    /// Monotherapy dose certificates in axis order; their doses are the intercepts.
    pub fn intercepts(&self) -> &[DoseInversionCertificate; 2] {
        &self.inversions
    }

    /// Returns the exact second dose on the isobole at the supplied first dose.
    ///
    /// # Errors
    /// Rejects first dose outside `[0, D₁]` or propagates algebraic budget limits.
    pub fn second_dose_at(
        &self,
        first_dose: &BigRational,
        limits: AllosteryLimits,
    ) -> Result<RealAlgebraic> {
        require(first_dose, "first dose", Nonnegative)?;
        let [first, second] = &self.inversions;
        let limits = limits.algebraic;
        let first = first.dose();
        match first.compare_rational_with_limits(first_dose, limits)? {
            Ordering::Less => return Err(AllosteryError::OutsideDomain("first dose on isobole")),
            Ordering::Equal => {
                return Ok(RealAlgebraic::from_rational_with_limits(
                    BigRational::zero(),
                    limits,
                )?);
            }
            Ordering::Greater if first_dose.is_zero() => {
                second.dose().verify_certificate_with_limits(limits)?;
                return Ok(second.dose().clone());
            }
            Ordering::Greater => {}
        }
        let fraction = dose_fraction(first_dose, first, limits)?;
        let one = RealAlgebraic::from_rational_with_limits(BigRational::one(), limits)?;
        Ok(one
            .subtract_with_limits(&fraction, limits)?
            .multiply_with_limits(second.dose(), limits)?)
    }

    /// Computes `d₁/D₁ + d₂/D₂` and compares it exactly with one.
    /// The comparison is conditional on the specified effect, not a prediction
    /// of the observed effect of the supplied combination.
    ///
    /// # Errors
    /// Rejects negative doses or propagates algebraic budget limits.
    pub fn certify(
        &self,
        doses: [&BigRational; 2],
        limits: AllosteryLimits,
    ) -> Result<LoeweCertificate> {
        let [first, second] = doses;
        require(first, "first dose", Nonnegative)?;
        require(second, "second dose", Nonnegative)?;
        let [first_inverse, second_inverse] = &self.inversions;
        let limits = limits.algebraic;
        let first_fraction = dose_fraction(first, first_inverse.dose(), limits)?;
        let second_fraction = dose_fraction(second, second_inverse.dose(), limits)?;
        let combination_index = first_fraction.add_with_limits(&second_fraction, limits)?;
        let versus_additivity =
            combination_index.compare_rational_with_limits(&BigRational::one(), limits)?;
        Ok(LoeweCertificate {
            doses: [first.clone(), second.clone()],
            combination_index,
            versus_additivity,
        })
    }

    /// Replays the two inversion certificates against the supplied monotherapies.
    ///
    /// # Errors
    /// Rejects different model equations or invalid evidence; propagates algebraic limits.
    pub fn verify(&self, models: [&DoseResponse; 2], limits: AllosteryLimits) -> Result<()> {
        for (inversion, model) in self.inversions.iter().zip(models) {
            inversion.verify(model, limits)?;
        }
        Ok(())
    }
}

impl LoeweCertificate {
    /// Recomputes the index from the isobole and checks the algebraic evidence.
    ///
    /// # Errors
    /// Rejects invalid evidence or propagates algebraic budget limits.
    pub fn verify(&self, isobole: &LoeweIsobole, limits: AllosteryLimits) -> Result<()> {
        let [first, second] = &self.doses;
        let expected = isobole.certify([first, second], limits)?;
        self.combination_index
            .verify_certificate_with_limits(limits.algebraic)?;
        if self.versus_additivity != expected.versus_additivity
            || !self
                .combination_index
                .equals_with_limits(&expected.combination_index, limits.algebraic)?
        {
            return Err(AllosteryError::InvalidCertificate(
                "Loewe combination index",
            ));
        }
        Ok(())
    }
}

fn dose_fraction(
    dose: &BigRational,
    intercept: &RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic> {
    if dose.is_zero() {
        return Ok(RealAlgebraic::from_rational_with_limits(
            BigRational::zero(),
            limits,
        )?);
    }
    if let Some(intercept) = intercept.exact_rational() {
        return Ok(RealAlgebraic::from_rational_with_limits(
            dose / intercept,
            limits,
        )?);
    }
    Ok(
        RealAlgebraic::from_rational_with_limits(dose.clone(), limits)?
            .divide_with_limits(intercept, limits)?,
    )
}
