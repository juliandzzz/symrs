use std::sync::LazyLock;

use num_bigint::BigInt;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::{FactorizationResource, WorkFailure, field};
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
) -> Result<IntegerPolynomial, WorkFailure> {
    if divisor.is_empty() {
        return Err(WorkFailure {
            resource: FactorizationResource::CoefficientBits,
            limit: bit_limit,
        });
    }
    let Some(divisor_degree) = divisor.len().checked_sub(1) else {
        return Ok(Vec::new());
    };
    let mut remainder = dividend.to_vec();
    trim(&mut remainder);
    while remainder.len() > divisor_degree {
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

pub(super) fn gcd_image_field() -> Zp64 {
    static FIELD: LazyLock<Zp64> =
        LazyLock::new(|| Zp64::new((1 << 61) - 1).expect("Mersenne prime"));
    *FIELD
}

pub(super) fn try_monic_gcd_image(
    left: &[BigInt],
    right: &[BigInt],
    bit_limit: u64,
    field: Zp64,
) -> Option<IntegerPolynomial> {
    debug_assert!(left.last().is_some_and(One::is_one));
    if left.len() == 1 || right.len() == 1 {
        return Some(vec![BigInt::one()]);
    }
    let image = field::gcd(
        field,
        &field::from_integers(field, left),
        &field::from_integers(field, right),
    );
    // The true monic gcd cannot lose degree modulo p. A common integer
    // divisor of the image degree therefore certifies maximality.
    if image == [1] {
        return Some(vec![BigInt::one()]);
    }
    let prime = field.characteristic();
    let candidate = image
        .into_iter()
        .map(|value| {
            if value > prime / 2 {
                -BigInt::from(prime - value)
            } else {
                BigInt::from(value)
            }
        })
        .collect::<Vec<_>>();
    let growth_per_step = coefficient_bits(&candidate) + 1;
    let divisor = compact_coefficients(&candidate);
    for input in [left, right] {
        // An unlucky image can propose a nonfactor with a large trial remainder.
        // Bound each multiply-subtract before trying both exact divisions.
        let steps = input.len().checked_sub(divisor.len())? as u64 + 1;
        let growth = growth_per_step.saturating_mul(steps);
        if coefficient_bits(input).saturating_add(growth) > bit_limit {
            return None;
        }
        TrialDividend::new(input).quotient(&divisor)?;
    }
    Some(candidate)
}

pub(super) fn gcd_primitive(
    left: &[BigInt],
    right: &[BigInt],
    bit_limit: u64,
) -> Result<IntegerPolynomial, WorkFailure> {
    let mut a = primitive_part(left, bit_limit)?;
    let mut b = primitive_part(right, bit_limit)?;
    while !b.is_empty() {
        let remainder = pseudo_remainder(&a, &b, bit_limit)?;
        a = b;
        b = remainder;
    }
    primitive_part(&a, bit_limit)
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

    pub(super) fn divide_monic(
        &self,
        divisor: &[BigInt],
        bit_limit: u64,
    ) -> Result<Option<IntegerPolynomial>, WorkFailure> {
        debug_assert!(divisor.last().is_some_and(One::is_one));
        let Some(quotient) = self.quotient(&compact_coefficients(divisor)) else {
            return Ok(None);
        };
        check_coefficient_bits(&quotient, bit_limit)?;
        Ok(Some(quotient))
    }

    fn quotient(&self, divisor: &[SmallInt]) -> Option<IntegerPolynomial> {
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
) -> Result<IntegerPolynomial, WorkFailure> {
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
        });
    }
    let mut result = Vec::with_capacity(polynomial.len());
    for (power, coefficient) in polynomial.iter().enumerate().take(degree) {
        let exponent = u32::try_from(degree - 1 - power).map_err(|_| WorkFailure {
            resource: FactorizationResource::Degree,
            limit: u64::from(u32::MAX),
        })?;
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
        let field = gcd_image_field();
        assert_eq!(
            try_monic_gcd_image(&repeated, &deriv, 64, field),
            Some([3, 1].map(BigInt::from).to_vec())
        );
        assert_eq!(try_monic_gcd_image(&repeated, &deriv, 4, field), None);
        assert_eq!(
            gcd_primitive(&repeated, &deriv, 4).unwrap(),
            [3, 1].map(BigInt::from)
        );
        assert_eq!(
            try_monic_gcd_image(&repeated, &[2, 1].map(BigInt::from), 64, field),
            Some(vec![BigInt::one()])
        );
        let unlucky = [(1_i64 << 61) - 1 + 3, 1].map(BigInt::from);
        assert_eq!(try_monic_gcd_image(&repeated, &unlucky, 256, field), None);
        assert_eq!(
            gcd_primitive(&repeated, &unlucky, 256).unwrap(),
            [BigInt::one()]
        );
    }
}
