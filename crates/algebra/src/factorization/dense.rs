use std::ops::ControlFlow;

use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::{FactorizationResource, InternalFailure, WorkFailure};
use crate::rational::univariate_images::try_gcd_image;
use crate::{SmallInt, Zp64};

pub(super) type IntegerPolynomial = Vec<BigInt>;

pub(super) fn trim(polynomial: &mut IntegerPolynomial) {
    while polynomial.last().is_some_and(Zero::is_zero) {
        polynomial.pop();
    }
}

pub(super) fn is_one(polynomial: &[BigInt]) -> bool {
    polynomial.len() == 1 && polynomial[0].is_one()
}

pub(super) fn coefficient_bits(polynomial: &[BigInt]) -> u64 {
    polynomial.iter().map(BigInt::bits).max().unwrap_or(0)
}

pub(super) fn check_coefficient_bits(polynomial: &[BigInt], limit: u64) -> Result<(), WorkFailure> {
    if coefficient_bits(polynomial) > limit {
        return Err(WorkFailure {
            resource: FactorizationResource::CoefficientBits,
            limit,
        });
    }
    Ok(())
}

pub(super) fn integer_gcd(left: &BigInt, right: &BigInt) -> BigInt {
    let mut a = left.abs();
    let mut b = right.abs();
    while !b.is_zero() {
        let remainder = &a % &b;
        a = b;
        b = remainder;
    }
    a
}

pub(super) fn content(polynomial: &[BigInt]) -> BigInt {
    let mut result = BigInt::zero();
    for coefficient in polynomial {
        result = integer_gcd(&result, coefficient);
        if result.is_one() {
            break;
        }
    }
    result
}

pub(super) fn primitive_part(
    polynomial: &[BigInt],
    bit_limit: u64,
) -> Result<IntegerPolynomial, WorkFailure> {
    let mut result = polynomial.to_vec();
    trim(&mut result);
    if result.is_empty() {
        return Ok(result);
    }
    let divisor = content(&result);
    if !divisor.is_zero() && !divisor.is_one() {
        for coefficient in &mut result {
            *coefficient /= &divisor;
        }
    }
    if result.last().is_some_and(Signed::is_negative) {
        for coefficient in &mut result {
            *coefficient = -std::mem::take(coefficient);
        }
    }
    check_coefficient_bits(&result, bit_limit)?;
    Ok(result)
}

pub(super) fn derivative(polynomial: &[BigInt]) -> IntegerPolynomial {
    if polynomial.len() <= 1 {
        return Vec::new();
    }
    let mut result = Vec::with_capacity(polynomial.len() - 1);
    for (degree, coefficient) in polynomial.iter().enumerate().skip(1) {
        result.push(coefficient * BigInt::from(degree));
    }
    trim(&mut result);
    result
}

pub(super) fn pseudo_remainder(
    dividend: &[BigInt],
    divisor: &[BigInt],
    bit_limit: u64,
) -> Result<IntegerPolynomial, InternalFailure> {
    if divisor.is_empty() {
        return Err(WorkFailure {
            resource: FactorizationResource::CoefficientBits,
            limit: bit_limit,
        }
        .into());
    }
    let Some(divisor_degree) = divisor.len().checked_sub(1) else {
        return Ok(Vec::new());
    };
    let mut remainder = dividend.to_vec();
    trim(&mut remainder);
    while remainder.len() > divisor_degree {
        symrs_core::check_cancelled()?;
        let shift = remainder.len() - divisor.len();
        let leading_remainder = remainder.last().cloned().unwrap_or_default();
        let leading_divisor = divisor.last().cloned().unwrap_or_default();
        for coefficient in &mut remainder {
            *coefficient *= &leading_divisor;
        }
        check_coefficient_bits(&remainder, bit_limit)?;
        for (index, coefficient) in divisor.iter().enumerate() {
            remainder[index + shift] -= &leading_remainder * coefficient;
        }
        check_coefficient_bits(&remainder, bit_limit)?;
        trim(&mut remainder);
        if !remainder.is_empty() {
            remainder = primitive_part(&remainder, bit_limit)?;
        }
    }
    Ok(remainder)
}

pub(super) fn try_monic_gcd_image(
    left: &[BigInt],
    right: &[BigInt],
    bit_limit: u64,
    fields: impl Iterator<Item = Zp64>,
) -> crate::modular::KernelResult<Option<IntegerPolynomial>> {
    debug_assert!(left.last().is_some_and(One::is_one));
    // Once the modulus exceeds twice the monic divisor height bound,
    // more primes cannot repair a coefficient-budget failure. Fall back
    // to exact arithmetic rather than iterating the entire prime stream.
    let bound_bits = coefficient_bits(left)
        .saturating_add(left.len() as u64)
        .saturating_add(u64::from(usize::BITS - left.len().leading_zeros()));
    try_gcd_image(left, right, fields, |candidate, bits| {
        if coefficient_bits(candidate) <= bit_limit
            && divides_both(candidate, left, right, bit_limit)
        {
            Ok(ControlFlow::Break(true))
        } else if bits > bound_bits {
            Ok(ControlFlow::Break(false))
        } else {
            Ok(ControlFlow::Continue(()))
        }
    })
}

fn divides_both(candidate: &[BigInt], left: &[BigInt], right: &[BigInt], bit_limit: u64) -> bool {
    let divisor = compact_coefficients(candidate);
    // A nonfactor may grow rapidly during trial division. Check actual
    // remainders rather than excluding valid high-degree lifts a priori.
    let within_limit = |value: &SmallInt| {
        value.map_integer(
            |word| u64::from(u64::BITS - word.unsigned_abs().leading_zeros()),
            BigInt::bits,
        ) <= bit_limit
    };
    [left, right].into_iter().all(|input| {
        let dividend = TrialDividend::new(input);
        dividend.accepts_constant(&candidate[0])
            && dividend.quotient(&divisor, within_limit).is_some()
    })
}

pub(super) fn gcd_primitive(
    left: &[BigInt],
    right: &[BigInt],
    bit_limit: u64,
) -> Result<IntegerPolynomial, InternalFailure> {
    let mut a = primitive_part(left, bit_limit)?;
    let mut b = primitive_part(right, bit_limit)?;
    while !b.is_empty() {
        let remainder = pseudo_remainder(&a, &b, bit_limit)?;
        a = b;
        b = remainder;
    }
    Ok(primitive_part(&a, bit_limit)?)
}

pub(super) fn exact_divide_monic(
    dividend: &[BigInt],
    divisor: &[BigInt],
    bit_limit: u64,
) -> Result<Option<IntegerPolynomial>, WorkFailure> {
    if is_one(divisor) {
        check_coefficient_bits(dividend, bit_limit)?;
        return Ok(Some(dividend.to_vec()));
    }
    TrialDividend::new(dividend).divide_monic(divisor, bit_limit)
}

pub(super) struct TrialDividend(Vec<SmallInt>);

impl TrialDividend {
    pub(super) fn new(polynomial: &[BigInt]) -> Self {
        Self(compact_coefficients(polynomial))
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn accepts_constant(&self, candidate: &BigInt) -> bool {
        let Some(constant) = self.0.first() else {
            return true;
        };
        if constant.is_zero() {
            return true;
        }
        !candidate.is_zero()
            && constant.map_integer(
                |word| {
                    candidate
                        .magnitude()
                        .to_u64()
                        .is_some_and(|d| word.unsigned_abs().is_multiple_of(d))
                },
                |wide| (wide % candidate).is_zero(),
            )
    }

    pub(super) fn divide_monic(
        &self,
        divisor: &[BigInt],
        bit_limit: u64,
    ) -> Result<Option<IntegerPolynomial>, WorkFailure> {
        debug_assert!(divisor.last().is_some_and(One::is_one));
        let Some(quotient) = self.quotient(&compact_coefficients(divisor), |_| true) else {
            return Ok(None);
        };
        check_coefficient_bits(&quotient, bit_limit)?;
        Ok(Some(quotient))
    }

    fn quotient(
        &self,
        divisor: &[SmallInt],
        within_limit: impl Fn(&SmallInt) -> bool,
    ) -> Option<IntegerPolynomial> {
        let (leading, lower) = divisor.split_last().expect("nonempty divisor");
        debug_assert!(leading.is_one());
        if self.len() < divisor.len() {
            return None;
        }
        let mut coefficients = self.0.clone();
        for shift in (0..=coefficients.len() - divisor.len()).rev() {
            let (remainder, quotient) = coefficients.split_at_mut(shift + lower.len());
            let leading = &quotient[0];
            if !leading.is_zero() {
                for (slot, coefficient) in remainder[shift..].iter_mut().zip(lower) {
                    if !coefficient.is_zero() {
                        *slot = slot.sub(&leading.mul(coefficient));
                        if !within_limit(slot) {
                            return None;
                        }
                    }
                }
            }
        }
        let (remainder, quotient) = coefficients.split_at(lower.len());
        remainder
            .iter()
            .all(SmallInt::is_zero)
            .then(|| quotient.iter().map(SmallInt::to_bigint).collect())
    }
}

fn compact_coefficients(polynomial: &[BigInt]) -> Vec<SmallInt> {
    polynomial
        .iter()
        .map(|value| {
            value
                .to_i64()
                .map_or_else(|| SmallInt::from(value.clone()), SmallInt::from)
        })
        .collect()
}

pub(super) fn multiply(
    left: &[BigInt],
    right: &[BigInt],
    bit_limit: u64,
) -> Result<IntegerPolynomial, WorkFailure> {
    if left.is_empty() || right.is_empty() {
        return Ok(Vec::new());
    }
    let result_len = left
        .len()
        .checked_add(right.len())
        .and_then(|length| length.checked_sub(1))
        .ok_or(WorkFailure {
            resource: FactorizationResource::Degree,
            limit: u64::try_from(usize::MAX).unwrap_or(u64::MAX),
        })?;
    let mut result = vec![BigInt::zero(); result_len];
    for (left_degree, left_coefficient) in left.iter().enumerate() {
        for (right_degree, right_coefficient) in right.iter().enumerate() {
            result[left_degree + right_degree] += left_coefficient * right_coefficient;
            if result[left_degree + right_degree].bits() > bit_limit {
                return Err(WorkFailure {
                    resource: FactorizationResource::CoefficientBits,
                    limit: bit_limit,
                });
            }
        }
    }
    trim(&mut result);
    Ok(result)
}

pub(super) fn monic_transform(
    polynomial: &[BigInt],
    bit_limit: u64,
) -> Result<IntegerPolynomial, InternalFailure> {
    let Some(degree) = polynomial.len().checked_sub(1) else {
        return Ok(Vec::new());
    };
    if degree == 0 {
        return Ok(vec![BigInt::one()]);
    }
    let leading = polynomial.last().cloned().unwrap_or_default();
    if leading.is_zero() || leading.is_negative() {
        return Err(WorkFailure {
            resource: FactorizationResource::CoefficientBits,
            limit: bit_limit,
        }
        .into());
    }
    let mut result = Vec::with_capacity(polynomial.len());
    for (power, coefficient) in polynomial.iter().enumerate().take(degree) {
        symrs_core::check_cancelled()?;
        let exponent = u32::try_from(degree - 1 - power).map_err(|_| WorkFailure {
            resource: FactorizationResource::Degree,
            limit: u64::from(u32::MAX),
        })?;
        if coefficient.is_zero() {
            result.push(BigInt::zero());
            continue;
        }
        let minimum_bits = leading
            .bits()
            .saturating_sub(1)
            .saturating_mul(u64::from(exponent))
            .saturating_add(coefficient.bits());
        if minimum_bits > bit_limit {
            return Err(WorkFailure {
                resource: FactorizationResource::CoefficientBits,
                limit: bit_limit,
            }
            .into());
        }
        result.push(coefficient * leading.pow(exponent));
    }
    result.push(BigInt::one());
    check_coefficient_bits(&result, bit_limit)?;
    Ok(result)
}

pub(super) fn substitute_scale(
    polynomial: &[BigInt],
    scale: &BigInt,
    bit_limit: u64,
) -> Result<IntegerPolynomial, WorkFailure> {
    let mut result = Vec::with_capacity(polynomial.len());
    let mut scale_power = BigInt::one();
    for (index, coefficient) in polynomial.iter().enumerate() {
        let value = coefficient * &scale_power;
        if value.bits() > bit_limit {
            return Err(WorkFailure {
                resource: FactorizationResource::CoefficientBits,
                limit: bit_limit,
            });
        }
        result.push(value);
        if index + 1 < polynomial.len() {
            scale_power *= scale;
            if scale_power.bits() > bit_limit.saturating_add(1) {
                return Err(WorkFailure {
                    resource: FactorizationResource::CoefficientBits,
                    limit: bit_limit,
                });
            }
        }
    }
    trim(&mut result);
    primitive_part(&result, bit_limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_filter_preserves_zero_and_signed_wide_factors() {
        let zero = TrialDividend::new(&[BigInt::zero(), BigInt::one()]);
        assert!(zero.accepts_constant(&BigInt::zero()));
        assert!(zero.accepts_constant(&BigInt::from(-9)));
        let min = TrialDividend::new(&[BigInt::from(i64::MIN), BigInt::one()]);
        assert!(min.accepts_constant(&(BigInt::one() << 63usize)));
        assert!(!min.accepts_constant(&(BigInt::one() << 64usize)));
        let wide = BigInt::from(3) << 110usize;
        let dividend = TrialDividend::new(&[&wide * -5, BigInt::one()]);
        assert!(dividend.accepts_constant(&wide));
        assert!(dividend.accepts_constant(&-wide));
        assert!(!dividend.accepts_constant(&BigInt::from(7)));
        assert!(!dividend.accepts_constant(&BigInt::zero()));
    }

    #[test]
    fn monic_trial_division_widens_and_preserves_the_quotient_bit_gate() {
        let a = BigInt::from(i64::MAX);
        let divisor = [a.clone(), BigInt::one()];
        let mut dividend = [-(&a * &a), BigInt::zero(), BigInt::one()];
        let quotient = [-a, BigInt::one()];
        assert_eq!(
            TrialDividend::new(&dividend)
                .divide_monic(&divisor, 63)
                .unwrap()
                .as_deref(),
            Some(quotient.as_slice())
        );
        assert!(matches!(
            TrialDividend::new(&dividend).divide_monic(&divisor, 62),
            Err(WorkFailure {
                resource: FactorizationResource::CoefficientBits,
                limit: 62
            })
        ));
        dividend[0] += 1;
        assert!(
            TrialDividend::new(&dividend)
                .divide_monic(&divisor, 62)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn only_accepts_modular_gcd_candidates_certified_over_the_integers() {
        let repeated = [9, 6, 1].map(BigInt::from);
        let deriv = [6, 2].map(BigInt::from);
        let fields = crate::modular::large_prime_fields(1);
        assert_eq!(
            try_monic_gcd_image(&repeated, &deriv, 4, fields.clone()).unwrap(),
            Some([3, 1].map(BigInt::from).to_vec())
        );
        assert_eq!(
            try_monic_gcd_image(&repeated, &deriv, 1, fields.clone()).unwrap(),
            None
        );
        assert_eq!(
            try_monic_gcd_image(&repeated, &[2, 1].map(BigInt::from), 64, fields.clone()).unwrap(),
            Some(vec![BigInt::one()])
        );
        let prime = fields.clone().next().unwrap().characteristic();
        let unlucky = [BigInt::from(prime + 3), BigInt::one()];
        assert_eq!(
            try_monic_gcd_image(&repeated, &unlucky, 256, fields.clone()).unwrap(),
            None
        );
        assert_eq!(
            super::super::gcd_monic(&repeated, &unlucky, 256, fields).unwrap(),
            [BigInt::one()]
        );
    }

    #[test]
    fn modular_gcd_lifts_wide_dense_factors_across_unlucky_primes() {
        for (degree, bits) in [(32, 85_usize), (64, 160), (128, 320)] {
            let mut common: Vec<_> = (0..degree).map(|i| BigInt::from(i + 1)).collect();
            common[0] = -(BigInt::one() << bits) - 3;
            common.push(BigInt::one());
            let mut cofactor = vec![BigInt::zero(); degree + 1];
            cofactor[0] = BigInt::one();
            cofactor[degree] = BigInt::one();
            let left = multiply(&common, &cofactor, 512).unwrap();
            // Coincident cofactors force a larger gcd before or during CRT.
            for unlucky in 0..=1 {
                let fields = crate::modular::large_prime_fields(8);
                cofactor[0] =
                    BigInt::from(fields.clone().nth(unlucky).unwrap().characteristic()) + 1;
                let right = multiply(&common, &cofactor, 512).unwrap();
                assert_eq!(
                    try_monic_gcd_image(&left, &right, 512, fields.clone().take(2)).unwrap(),
                    None
                );
                assert_eq!(
                    try_monic_gcd_image(&left, &right, 512, fields)
                        .unwrap()
                        .as_ref(),
                    Some(&common)
                );
            }
        }
    }
}
