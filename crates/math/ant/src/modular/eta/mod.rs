use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs_algebra::{integer_gcd, linear::CanonicalRing, series::product_coefficient};

use super::level::FactoredLevel;
use super::{ModularLimits, QExpansion};
use crate::{AntError, Result};

/// An eta quotient ∏₍δ,r₎ η(δz)ʳ certified holomorphic on Γ₀(N) with trivial character.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EtaQuotient {
    level: u64,
    weight: u32,
    factors: Vec<(u64, i32)>,
    order_at_infinity: BigInt,
    cusp_form: bool,
}

impl EtaQuotient {
    pub(super) fn certify(
        level: &FactoredLevel,
        factors: &[(u64, i32)],
        limits: ModularLimits,
    ) -> Result<Self> {
        let divisors = level.divisors();
        let number = level.number();
        if factors.len() > divisors.len() {
            return Err(AntError::InvalidInput(
                "too many distinct eta factors for the level",
            ));
        }
        let mut factors = factors.to_vec();
        factors.sort_unstable_by_key(|&(delta, _)| delta);
        if factors
            .iter()
            .any(|&(delta, _)| delta == 0 || !number.is_multiple_of(delta))
            || factors.windows(2).any(|pair| pair[0].0 == pair[1].0)
        {
            return Err(AntError::InvalidInput(
                "eta indices must be distinct divisors of the level",
            ));
        }
        factors.retain(|&(_, exponent)| exponent != 0);
        let double_weight: i128 = factors.iter().map(|&(_, e)| i128::from(e)).sum();
        if double_weight < 0 || double_weight % 4 != 0 {
            return Err(AntError::InvalidInput(
                "eta weight must be nonnegative and even for trivial character",
            ));
        }
        let weight = u32::try_from(double_weight / 2)
            .map_err(|_| AntError::ResourceLimit("eta quotient weight"))?;
        limits.check_weight(weight)?;
        let infinity_numerator: BigInt = factors.iter().map(|&(d, r)| BigInt::from(d) * r).sum();
        let zero_numerator: BigInt = factors
            .iter()
            .map(|&(d, r)| BigInt::from(number / d) * r)
            .sum();
        if !(&infinity_numerator % 24_u32).is_zero() || !(&zero_numerator % 24_u32).is_zero() {
            return Err(AntError::InvalidInput(
                "eta quotient fails a mod-24 congruence",
            ));
        }
        if !has_square_character(level, &factors) {
            return Err(AntError::InvalidInput(
                "eta quotient does not have trivial character",
            ));
        }
        if infinity_numerator.is_negative() || zero_numerator.is_negative() {
            return Err(AntError::InvalidInput("eta quotient has a pole at a cusp"));
        }
        let mut cusp_form = !infinity_numerator.is_zero() && !zero_numerator.is_zero();
        for c in divisors.into_iter().filter(|&c| c != 1 && c != number) {
            // The order at denominator c has the sign of Σ rδ gcd(c, δ)² / δ.
            let c = BigInt::from(c);
            let numerator: BigInt = factors
                .iter()
                .map(|&(d, r)| {
                    let gcd = integer_gcd(&c, &BigInt::from(d));
                    &gcd * &gcd * (number / d) * r
                })
                .sum();
            if numerator.is_negative() {
                return Err(AntError::InvalidInput("eta quotient has a pole at a cusp"));
            }
            cusp_form &= !numerator.is_zero();
        }
        Ok(Self {
            level: number,
            weight,
            factors,
            order_at_infinity: infinity_numerator / 24_u32,
            cusp_form,
        })
    }

    /// Returns the level at which the quotient was certified.
    #[must_use]
    pub const fn level(&self) -> u64 {
        self.level
    }

    /// Returns the modular weight.
    #[must_use]
    pub const fn weight(&self) -> u32 {
        self.weight
    }

    /// Reports whether the eta quotient vanishes at every cusp.
    #[must_use]
    pub const fn is_cusp_form(&self) -> bool {
        self.cusp_form
    }

    /// Computes the q-expansion at infinity.
    ///
    /// # Errors
    /// Returns an error if precision is zero or above its limit.
    pub fn q_expansion(&self, precision: usize, limits: ModularLimits) -> Result<QExpansion> {
        limits.check_precision(precision)?;
        Ok(QExpansion::from_integer_series(
            self.integer_expansion(precision)?,
        ))
    }

    pub(super) fn integer_expansion(&self, precision: usize) -> Result<Vec<BigInt>> {
        let order = if self.order_at_infinity < BigInt::from(precision) {
            self.order_at_infinity
                .to_usize()
                .expect("nonnegative order fits precision")
        } else {
            precision
        };
        expand_eta(&self.factors, order, precision)
    }
}

/// Returns the weight-12 level-one discriminant q ∏ₙ₌₁∞(1 − qⁿ)²⁴.
///
/// # Errors
/// Returns an error if weight 12 or the requested positive precision exceeds the limits.
pub fn delta(precision: usize, limits: ModularLimits) -> Result<QExpansion> {
    limits.check_weight(12)?;
    limits.check_precision(precision)?;
    delta_expansion(precision)
}

pub(super) fn delta_expansion(precision: usize) -> Result<QExpansion> {
    Ok(QExpansion::from_integer_series(expand_eta(
        &[(1, 24)],
        1,
        precision,
    )?))
}

fn has_square_character(level: &FactoredLevel, factors: &[(u64, i32)]) -> bool {
    level.prime_powers().iter().all(|&(prime, _)| {
        let mut odd = false;
        for &(mut delta, _) in factors.iter().filter(|&&(_, r)| r % 2 != 0) {
            while delta.is_multiple_of(prime) {
                odd = !odd;
                delta /= prime;
            }
        }
        !odd
    })
}

fn expand_eta(factors: &[(u64, i32)], order: usize, precision: usize) -> Result<Vec<BigInt>> {
    symrs_core::check_cancelled()?;
    let mut coefficients = vec![BigInt::zero(); precision];
    let Some((constant, positive)) = coefficients
        .get_mut(order..)
        .and_then(<[_]>::split_first_mut)
    else {
        return Ok(coefficients);
    };
    *constant = BigInt::one();
    let tail_precision = positive.len() + 1;
    // For the unit part F, compute q F'/F by summing geometric series.
    let mut logarithmic = vec![BigInt::zero(); tail_precision];
    for &(delta, r) in factors {
        let Ok(delta) = usize::try_from(delta) else {
            // No multiple can occur within the requested precision.
            continue;
        };
        for index in (delta..tail_precision).step_by(delta) {
            let contribution = BigInt::from(index) * r;
            for term in logarithmic[index..].iter_mut().step_by(index) {
                symrs_core::check_cancelled()?;
                *term -= &contribution;
            }
        }
    }
    for n in 1..tail_precision {
        let sum = product_coefficient(
            &coefficients[order..order + n],
            &logarithmic,
            n,
            &CanonicalRing,
        )?;
        coefficients[order + n] = sum / n;
    }
    Ok(coefficients)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modular::Gamma0;

    #[test]
    fn eta_quotient_checks_character_congruences_and_cusp_poles() {
        let limits = ModularLimits::default();
        let g = Gamma0::new(5, limits).unwrap();
        let nontrivial = g.eta_quotient(&[(1, 19), (5, 1)], limits);
        assert_eq!(
            nontrivial,
            Err(AntError::InvalidInput(
                "eta quotient does not have trivial character"
            ))
        );
        assert!(g.eta_quotient(&[(1, 24), (1, -24)], limits).is_err());
        assert!(g.eta_quotient(&[(1, 2), (5, 2)], limits).is_err());
        let pole_at_zero = g.eta_quotient(&[(1, -24), (5, 24)], limits);
        assert_eq!(
            pole_at_zero,
            Err(AntError::InvalidInput("eta quotient has a pole at a cusp"))
        );
        let oldform = g.eta_quotient(&[(5, 24)], limits).unwrap();
        assert!(oldform.is_cusp_form());
        let d = oldform.integer_expansion(11).unwrap();
        assert_eq!(d[5], BigInt::one());
        assert_eq!(d[10], BigInt::from(-24));
        assert_eq!(
            oldform.integer_expansion(5).unwrap(),
            vec![BigInt::zero(); 5]
        );
    }

    #[test]
    fn eta_quotient_with_denominators_is_exact() {
        let limits = ModularLimits::default();
        let group = Gamma0::new(2, limits).unwrap();
        let eta = group.eta_quotient(&[(1, 32), (2, -16)], limits).unwrap();
        assert!(!eta.is_cusp_form());
        assert_eq!(
            eta.integer_expansion(4).unwrap(),
            [1, -32, 480, -4480].map(BigInt::from)
        );
    }
}
